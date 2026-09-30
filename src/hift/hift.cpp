#include "velum/hift/hift.h"

#include "internal.h"
#include "velum/backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace velum::hift {

std::string module_name() {
  return "hift (CausalHiFTGenerator: f0/SineGen2 + upsample/resblock net + ISTFT; GGML CPU, implemented)";
}

namespace {

// Mel frames of left (causal) context prepended to each chunk, and right
// (conv_pre look-ahead) context appended, so the chunk's interior frames are
// computed from the same inputs as whole-sequence inference. The left context
// must exceed the causal receptive field of the resblock stacks (~21 mel frames
// at the input); the right context only needs to cover conv_pre's 4-frame
// look-right. The interior frames then match whole-sequence inference up to
// float32 round-off (CUDA GEMM accumulation order differs with the chunk's
// tensor shapes) — no phase jump at the chunk boundaries.
constexpr int CHUNK_LEFT_CTX = 32;   // mel frames
constexpr int CHUNK_RIGHT_CTX = 8;   // mel frames

// Mel->source frames: TOTAL_SCALE / ISTFT_HOP = 120 STFT frames per mel frame.
constexpr int STFT_PER_MEL = TOTAL_SCALE / ISTFT_HOP;  // 120

void read_tensor(ggml_tensor* t, std::vector<float>& dst) {
  dst.resize(ggml_nelements(t));
  ggml_backend_tensor_get(t, dst.data(), 0, ggml_nbytes(t));
}

// A causal ResBlock: 3x (snake1 -> conv1(dilation) -> snake2 -> conv2(dil=1)),
// each with a residual add. `k` is the kernel size (same for all 6 convs); the
// conv1 dilations are RESBLOCK_DILATIONS == {1, 3, 5}.
ggml_tensor* build_resblock(ggml_context* ctx, const ResBlockW& rb,
                            ggml_tensor* x, int k, TensorInit* init) {
  for (int j = 0; j < 3; j++) {
    ggml_tensor* xt = snake(ctx, x, rb.act1[j], init);
    xt = conv1d_f32(ctx, rb.conv1[j].w,
                    pad_zeros(ctx, xt, RESBLOCK_DILATIONS[j] * (k - 1), 0, init),
                    rb.conv1[j].b, 1, RESBLOCK_DILATIONS[j]);
    xt = snake(ctx, xt, rb.act2[j], init);
    xt = conv1d_f32(ctx, rb.conv2[j].w,
                    pad_zeros(ctx, xt, k - 1, 0, init),
                    rb.conv2[j].b, 1, 1);
    x = ggml_add(ctx, xt, x);
  }
  return x;
}

// Build the conv-network graph (conv_pre + upsample/resblock + conv_post) over a
// mel of T_MEL frames and a source STFT of N_FRAMES frames. Fills `g` (including
// the per-stage capture pointers used by HiFTDebug) and the graph `g->gf`. The
// ctx must be no_alloc; the caller allocates the backend buffer afterwards and
// then calls init->apply().
void build_graph(ggml_context* ctx, const HiFTWeights& w, int T_MEL, int N_FRAMES,
                 HiFTGraph* g, TensorInit* init) {
  g->mel_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T_MEL, IN_CH, 1);
  ggml_set_input(g->mel_in);

  g->s_stft_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N_FRAMES, OUT_CH, 1);
  ggml_set_input(g->s_stft_in);

  // conv_pre: CausalConv1d(80 -> 512, k=5, right) -> pad right 4.
  ggml_tensor* x = conv1d_f32(ctx, w.conv_pre.w,
                              pad_zeros(ctx, g->mel_in, 0, CONV_PRE_LOOK_RIGHT, init),
                              w.conv_pre.b, 1, 1);
  g->conv_pre = x;  // [T_MEL, 512, 1]

  for (int i = 0; i < NUM_UPS; i++) {
    x = ggml_leaky_relu(ctx, x, LRELU_SLOPE, false);
    g->ups_lrelu[i] = x;

    // CausalConv1dUpsample: nearest xrate -> pad left (k-1) -> conv(k, stride=1).
    ggml_tensor* u = nearest_upsample(ctx, x, UPSAMPLE_RATES[i]);
    u = conv1d_f32(ctx, w.ups[i].w,
                   pad_zeros(ctx, u, UPSAMPLE_KERNELS[i] - 1, 0, init),
                   w.ups[i].b, 1, 1);
    x = u;
    g->ups[i] = x;

    if (i == NUM_UPS - 1) {
      x = reflection_pad_left1(ctx, x);
      g->reflection_pad = x;
    }

    // source: CausalConv1dDownSample (u==1 -> plain CausalConv1d k=1).
    ggml_tensor* si;
    if (SRC_DOWN_STRIDES[i] == 1) {
      si = conv1d_f32(ctx, w.source_downs[i].w, g->s_stft_in, w.source_downs[i].b, 1, 1);
    } else {
      si = conv1d_f32(ctx, w.source_downs[i].w,
                      pad_zeros(ctx, g->s_stft_in, SRC_DOWN_STRIDES[i] - 1, 0, init),
                      w.source_downs[i].b, SRC_DOWN_STRIDES[i], 1);
    }
    g->source_downs[i] = si;
    si = build_resblock(ctx, w.source_resblocks[i], si, SRC_RB_KERNELS[i], init);
    g->source_resblocks[i] = si;

    x = ggml_add(ctx, x, si);
    g->fusion[i] = x;

    // num_kernels ResBlocks, summed, then / num_kernels.
    ggml_tensor* xs = nullptr;
    for (int j = 0; j < NUM_KERNELS; j++) {
      ggml_tensor* r = build_resblock(ctx, w.resblocks[i * NUM_KERNELS + j], x,
                                      RESBLOCK_KERNELS[j], init);
      g->resblock_out[i * NUM_KERNELS + j] = r;
      xs = (xs == nullptr) ? r : ggml_add(ctx, xs, r);
    }
    x = ggml_scale(ctx, xs, 1.0f / (float)NUM_KERNELS);
    g->post_resblocks[i] = x;
  }

  // final: leaky_relu -> conv_post (CausalConv1d(64 -> 18, k=7, left) -> pad left 6).
  // NB: the final leaky_relu uses F.leaky_relu's *default* slope 0.01, unlike the
  // per-stage leaky_relu which uses self.lrelu_slope = 0.1 (see generator.py).
  x = ggml_leaky_relu(ctx, x, 0.01f, false);
  g->final_lrelu = x;
  x = conv1d_f32(ctx, w.conv_post.w, pad_zeros(ctx, x, 6, 0, init), w.conv_post.b, 1, 1);
  g->conv_post = x;  // [N_FRAMES, 18, 1]

  // magnitude = exp(x[:, :9]); phase = sin(x[:, 9:]).
  ggml_tensor* mag_view = ggml_view_3d(ctx, x, N_FRAMES, N_BINS, 1,
                                        x->nb[1], x->nb[2], 0);
  ggml_tensor* pha_view = ggml_view_3d(ctx, x, N_FRAMES, N_BINS, 1,
                                        x->nb[1], x->nb[2], N_BINS * x->nb[1]);
  g->magnitude = ggml_exp(ctx, mag_view);
  g->phase = ggml_sin(ctx, pha_view);

  g->gf = ggml_new_graph(ctx);
  ggml_build_forward_expand(g->gf, g->magnitude);
  ggml_build_forward_expand(g->gf, g->phase);
}

// Allocate the graph's backend buffer, run it, and read magnitude/phase back to
// host (each [c][t], N_BINS*N_FRAMES row-major). Optionally captures every stage
// into `debug` (whole-sequence path only). Returns false (setting *oom) on an
// allocation failure.
bool run_graph(ggml_backend_t backend, ggml_context* ctx, HiFTGraph* g,
               TensorInit* init, const std::vector<float>& mel,
               const std::vector<float>& s_stft, std::vector<float>& magnitude,
               std::vector<float>& phase, HiFTDebug* debug, bool* oom) {
  // The static ctx allocator would hold all 72 conv im2col tensors plus every
  // activation simultaneously (~6.8 GiB for a single segment); the graph
  // allocator reuses buffers across each tensor's topological lifetime. This
  // graph runs once (unlike the Flow DiT, which loops), so only the debug-capture
  // tensors need pinning — they are read back after the compute.
  ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
  ggml_gallocr_t galloc = ggml_gallocr_new(buft);
  if (debug) {
    ggml_set_output(g->conv_pre);
    for (int i = 0; i < NUM_UPS; i++) {
      ggml_set_output(g->ups_lrelu[i]);
      ggml_set_output(g->ups[i]);
      ggml_set_output(g->source_downs[i]);
      ggml_set_output(g->source_resblocks[i]);
      ggml_set_output(g->fusion[i]);
      ggml_set_output(g->post_resblocks[i]);
    }
    for (int i = 0; i < NUM_UPS * NUM_KERNELS; i++)
      ggml_set_output(g->resblock_out[i]);
    ggml_set_output(g->reflection_pad);
    ggml_set_output(g->final_lrelu);
    ggml_set_output(g->conv_post);
  }
  if (!ggml_gallocr_reserve(galloc, g->gf) || !ggml_gallocr_alloc_graph(galloc, g->gf)) {
    size_t need = 0;
    ggml_gallocr_reserve_n_size(galloc, g->gf, nullptr, nullptr, &need);
    report_oom(backend, "hift vocoder graph", need);
    ggml_gallocr_free(galloc);
    if (oom) *oom = true;
    return false;
  }
  init->apply();
  ggml_backend_tensor_set(g->mel_in, mel.data(), 0, sizeof(float) * mel.size());
  ggml_backend_tensor_set(g->s_stft_in, s_stft.data(), 0, sizeof(float) * s_stft.size());
  ggml_backend_graph_compute(backend, g->gf);

  read_tensor(g->magnitude, magnitude);
  read_tensor(g->phase, phase);

  if (debug) {
    debug->s_stft = s_stft;
    read_tensor(g->conv_pre, debug->conv_pre);
    for (int i = 0; i < NUM_UPS; i++) {
      read_tensor(g->ups_lrelu[i], debug->ups_lrelu[i]);
      read_tensor(g->ups[i], debug->ups[i]);
      read_tensor(g->source_downs[i], debug->source_downs[i]);
      read_tensor(g->source_resblocks[i], debug->source_resblocks[i]);
      read_tensor(g->fusion[i], debug->fusion[i]);
      read_tensor(g->post_resblocks[i], debug->post_resblocks[i]);
    }
    debug->resblocks.resize(NUM_UPS * NUM_KERNELS);
    for (int i = 0; i < NUM_UPS * NUM_KERNELS; i++)
      read_tensor(g->resblock_out[i], debug->resblocks[i]);
    read_tensor(g->reflection_pad, debug->reflection_pad);
    read_tensor(g->final_lrelu, debug->final_lrelu);
    read_tensor(g->conv_post, debug->conv_post);
    debug->magnitude = magnitude;
    debug->phase = phase;
  }

  ggml_gallocr_free(galloc);
  return true;
}

// Scratch metadata budget for a graph ctx (matches the whole-sequence vocode).
const size_t kGraphMem = ggml_tensor_overhead() * (size_t)65536 + ggml_graph_overhead();

}  // namespace

struct HiftVocoder::Impl {
  ggml_backend_t backend = nullptr;
  HiFTWeights w;
  bool loaded = false;

  // Chunked-inference max mel frames per chunk (0 = whole-sequence). See
  // set_chunk_mel(). The whole-sequence path is used automatically when the mel
  // fits in one chunk.
  int chunk_mel = 0;

  // SineGen2 fixed source buffers (from load_source): the full 300 s noise bank,
  // sliced per call. Empty until load_source succeeds.
  std::vector<float> rand_ini;      // (NB_HARM + 1)
  std::vector<float> sine_waves;    // (SINE_MAX_SAMPLES * (NB_HARM + 1)) row-major
  bool source_loaded = false;
};

HiftVocoder::HiftVocoder() : impl_(new Impl()) {}

HiftVocoder::~HiftVocoder() {
  if (impl_) {
    if (impl_->w.buffer) ggml_backend_buffer_free(impl_->w.buffer);
    if (impl_->w.ctx) ggml_free(impl_->w.ctx);
    if (impl_->backend) ggml_backend_free(impl_->backend);
    delete impl_;
  }
}

bool HiftVocoder::load(const std::string& path, bool* oom) {
  if (oom) *oom = false;
  if (impl_->loaded) return true;
  impl_->backend = backend_init_best();
  if (!impl_->backend) return false;
  if (!load_weights(path, impl_->backend, &impl_->w, oom)) {
    ggml_backend_free(impl_->backend);
    impl_->backend = nullptr;
    return false;
  }
  impl_->loaded = true;
  return true;
}

namespace {

// On-disk layout of the asset written by tests/export_hift_source.py.
constexpr uint32_t HSRC_MAGIC = 0x43525348;  // "HSRC"
constexpr uint32_t HSRC_VERSION = 1;

}  // namespace

bool HiftVocoder::load_source(const std::string& path) {
  if (!impl_) return false;
  if (impl_->source_loaded) return true;

  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    std::fprintf(stderr, "hift: cannot open source asset %s\n", path.c_str());
    return false;
  }

  uint32_t magic = 0, version = 0, harmonic_dim = 0;
  uint64_t sine_max = 0;
  bool ok = std::fread(&magic, 4, 1, f) == 1 &&
            std::fread(&version, 4, 1, f) == 1 &&
            std::fread(&harmonic_dim, 4, 1, f) == 1 &&
            std::fread(&sine_max, 8, 1, f) == 1;
  if (!ok || magic != HSRC_MAGIC || version != HSRC_VERSION ||
      harmonic_dim != (uint32_t)(NB_HARM + 1) || sine_max != (uint64_t)SINE_MAX_SAMPLES) {
    std::fprintf(stderr,
                 "hift: bad source asset header in %s (magic=%08x ver=%u dim=%u max=%llu)\n",
                 path.c_str(), magic, version, harmonic_dim,
                 (unsigned long long)sine_max);
    std::fclose(f);
    return false;
  }

  const size_t rand_n = (size_t)harmonic_dim;
  const size_t wave_n = (size_t)sine_max * harmonic_dim;
  impl_->rand_ini.resize(rand_n);
  impl_->sine_waves.resize(wave_n);
  ok = std::fread(impl_->rand_ini.data(), 4, rand_n, f) == rand_n &&
       std::fread(impl_->sine_waves.data(), 4, wave_n, f) == wave_n;
  std::fclose(f);
  if (!ok) {
    std::fprintf(stderr, "hift: short read on source asset %s\n", path.c_str());
    impl_->rand_ini.clear();
    impl_->sine_waves.clear();
    return false;
  }

  impl_->source_loaded = true;
  return true;
}

const std::vector<float>& HiftVocoder::source_rand_ini() const {
  return impl_->rand_ini;
}

const std::vector<float>& HiftVocoder::source_sine_waves() const {
  return impl_->sine_waves;
}

void HiftVocoder::set_chunk_mel(int frames) {
  impl_->chunk_mel = frames < 0 ? 0 : frames;
}

size_t HiftVocoder::estimate_graph_bytes(int t_mel) const {
  if (!impl_ || !impl_->loaded) return 0;
  const int n_frames = t_mel * STFT_PER_MEL + 1;
  ggml_init_params gp = {.mem_size = kGraphMem, .mem_buffer = nullptr, .no_alloc = true};
  ggml_context* gctx = ggml_init(gp);
  if (!gctx) return 0;
  TensorInit init;
  HiFTGraph g;
  build_graph(gctx, impl_->w, t_mel, n_frames, &g, &init);
  // Measure the graph allocator's peak (topological buffer reuse) without
  // committing device memory — the number the pre-check compares against free
  // VRAM, and it stays accurate as the allocation strategy changes.
  ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(impl_->backend);
  ggml_gallocr_t galloc = ggml_gallocr_new(buft);
  size_t nbytes = 0;
  ggml_gallocr_reserve_n_size(galloc, g.gf, nullptr, nullptr, &nbytes);
  ggml_gallocr_free(galloc);
  ggml_free(gctx);
  return nbytes;
}

bool HiftVocoder::vocode(const std::vector<float>& mel,
                        const std::vector<float>& rand_ini,
                        const std::vector<float>& sine_waves_buf,
                        std::vector<float>& audio,
                        HiFTDebug* debug,
                        bool* oom) {
  if (oom) *oom = false;
  if (!impl_ || !impl_->loaded) return false;
  if (mel.size() % IN_CH != 0) return false;
  const int T_MEL = (int)(mel.size() / IN_CH);          // mel frames
  const int L_S = T_MEL * TOTAL_SCALE;                  // excitation samples
  const int N_FRAMES = L_S / ISTFT_HOP + 1;             // STFT frames
  if (rand_ini.size() != (size_t)(NB_HARM + 1)) return false;
  if (sine_waves_buf.size() != (size_t)L_S * (NB_HARM + 1)) return false;

  // ---- host: mel -> f0 (float64 predictor), cast back to float32 ----
  std::vector<double> mel_d((size_t)IN_CH * T_MEL);
  for (int c = 0; c < IN_CH; c++)
    for (int t = 0; t < T_MEL; t++)
      mel_d[(size_t)c * T_MEL + t] = (double)mel[(size_t)c * T_MEL + t];

  std::vector<double> f0_f64;
  f0_predict(f0_f64, mel_d, impl_->w);

  std::vector<float> f0(T_MEL);
  for (int t = 0; t < T_MEL; t++) f0[t] = (float)f0_f64[t];

  // ---- host: f0 -> source excitation -> s_stft ----
  std::vector<float> s_stft, sine_wavs, sine_merge;
  source_stft(f0, rand_ini, sine_waves_buf, impl_->w, s_stft, &sine_wavs, &sine_merge);

  // ---- GGML graph: conv_pre + upsample/resblock net + conv_post ----
  // no_alloc=true: the ctx holds only tensor/graph metadata; the actual data
  // (mostly the 72 conv im2col tensors) lives in the backend buffer allocated
  // after the graph is built.
  ggml_init_params gp = {.mem_size = kGraphMem, .mem_buffer = nullptr, .no_alloc = true};
  ggml_context* gctx = ggml_init(gp);
  if (!gctx) {
    fprintf(stderr, "hift: ggml_init failed for graph_mem=%zu (T_MEL=%d)\n",
            (size_t)kGraphMem, T_MEL);
    return false;
  }

  HiFTGraph g;
  TensorInit init;
  build_graph(gctx, impl_->w, T_MEL, N_FRAMES, &g, &init);

  std::vector<float> magnitude, phase;
  const bool ok = run_graph(impl_->backend, gctx, &g, &init, mel, s_stft,
                            magnitude, phase, debug, oom);
  ggml_free(gctx);
  if (!ok) return false;

  // ---- host: ISTFT -> clamp ----
  std::vector<float> istft_raw;
  istft(magnitude, phase, istft_raw);
  audio.assign(L_S, 0.0f);
  for (int i = 0; i < L_S; i++) {
    float v = istft_raw[i];
    if (v > AUDIO_LIMIT) v = AUDIO_LIMIT;
    if (v < -AUDIO_LIMIT) v = -AUDIO_LIMIT;
    audio[i] = v;
  }

  if (debug) {
    debug->f0 = f0;
    debug->sine_wavs = sine_wavs;
    debug->sine_merge = sine_merge;
    debug->istft = istft_raw;
    debug->speech = audio;
  }

  return true;
}

bool HiftVocoder::vocode_chunked(const std::vector<float>& mel,
                                 const std::vector<float>& rand_ini,
                                 const std::vector<float>& sine_waves_buf,
                                 std::vector<float>& audio, bool* oom) {
  if (oom) *oom = false;
  const int T_MEL = (int)(mel.size() / IN_CH);
  const int L_S = T_MEL * TOTAL_SCALE;
  const int N_FRAMES = L_S / ISTFT_HOP + 1;

  // ---- host: mel -> f0 -> source, once over the whole sequence (phase-continuous,
  // so chunk boundaries have no source-phase jump) ----
  std::vector<double> mel_d((size_t)IN_CH * T_MEL);
  for (int c = 0; c < IN_CH; c++)
    for (int t = 0; t < T_MEL; t++)
      mel_d[(size_t)c * T_MEL + t] = (double)mel[(size_t)c * T_MEL + t];
  std::vector<double> f0_f64;
  f0_predict(f0_f64, mel_d, impl_->w);
  std::vector<float> f0(T_MEL);
  for (int t = 0; t < T_MEL; t++) f0[t] = (float)f0_f64[t];
  std::vector<float> s_stft;
  source_stft(f0, rand_ini, sine_waves_buf, impl_->w, s_stft, nullptr, nullptr);

  // ---- chunked conv network -> per-chunk magnitude/phase ----
  std::vector<float> mag_full((size_t)N_BINS * N_FRAMES, 0.0f);
  std::vector<float> pha_full((size_t)N_BINS * N_FRAMES, 0.0f);

  const int chunk = impl_->chunk_mel;
  bool first = true;
  for (int m0 = 0; m0 < T_MEL; m0 += chunk) {
    const int m1 = std::min(m0 + chunk, T_MEL);
    const int mlo = std::max(0, m0 - CHUNK_LEFT_CTX);
    const int mhi = std::min(T_MEL, m1 + CHUNK_RIGHT_CTX);
    const int cT = mhi - mlo;                      // chunk mel frames
    const int cN = cT * STFT_PER_MEL + 1;          // chunk STFT frames

    // Slice mel [c][t] -> [c][cT] and s_stft [c][f] -> [c][cN].
    std::vector<float> mel_c((size_t)cT * IN_CH);
    for (int c = 0; c < IN_CH; c++)
      for (int t = 0; t < cT; t++)
        mel_c[(size_t)c * cT + t] = mel[(size_t)c * T_MEL + (mlo + t)];
    std::vector<float> sstft_c((size_t)cN * OUT_CH);
    for (int c = 0; c < OUT_CH; c++)
      for (int f = 0; f < cN; f++)
        sstft_c[(size_t)c * cN + f] = s_stft[(size_t)c * N_FRAMES + (mlo * STFT_PER_MEL + f)];

    ggml_init_params gp = {.mem_size = kGraphMem, .mem_buffer = nullptr, .no_alloc = true};
    ggml_context* gctx = ggml_init(gp);
    if (!gctx) return false;
    HiFTGraph g;
    TensorInit init;
    build_graph(gctx, impl_->w, cT, cN, &g, &init);

    std::vector<float> mag_c, pha_c;
    const bool ok = run_graph(impl_->backend, gctx, &g, &init, mel_c, sstft_c,
                              mag_c, pha_c, nullptr, oom);
    ggml_free(gctx);
    if (!ok) return false;

    // Copy the interior (mel frames [m0, m1)) into the global magnitude/phase.
    // Chunk-local frame f maps to global frame mlo*120 + f (for f >= 1); frame 0
    // is the chunk's reflection frame, only correct at the global start.
    if (first) {
      for (int k = 0; k < N_BINS; k++) {
        mag_full[(size_t)k * N_FRAMES + 0] = mag_c[(size_t)k * cN + 0];
        pha_full[(size_t)k * N_FRAMES + 0] = pha_c[(size_t)k * cN + 0];
      }
      first = false;
    }
    const int f_lo = (m0 - mlo) * STFT_PER_MEL + 1;
    const int f_hi = (m1 - mlo) * STFT_PER_MEL + 1;
    for (int f = f_lo; f < f_hi; f++) {
      const int g = mlo * STFT_PER_MEL + f;
      for (int k = 0; k < N_BINS; k++) {
        mag_full[(size_t)k * N_FRAMES + g] = mag_c[(size_t)k * cN + f];
        pha_full[(size_t)k * N_FRAMES + g] = pha_c[(size_t)k * cN + f];
      }
    }
  }

  // ---- host: single global ISTFT -> clamp ----
  std::vector<float> istft_raw;
  istft(mag_full, pha_full, istft_raw);
  audio.assign(L_S, 0.0f);
  for (int i = 0; i < L_S; i++) {
    float v = istft_raw[i];
    if (v > AUDIO_LIMIT) v = AUDIO_LIMIT;
    if (v < -AUDIO_LIMIT) v = -AUDIO_LIMIT;
    audio[i] = v;
  }
  return true;
}

bool HiftVocoder::vocode(const std::vector<float>& mel, std::vector<float>& audio,
                        HiFTDebug* debug, bool* oom) {
  if (oom) *oom = false;
  if (!impl_ || !impl_->loaded || !impl_->source_loaded) return false;
  if (mel.size() % IN_CH != 0) return false;
  const int T_MEL = (int)(mel.size() / IN_CH);
  const int L_S = T_MEL * TOTAL_SCALE;
  const size_t need = (size_t)L_S * (NB_HARM + 1);
  if (impl_->rand_ini.size() != (size_t)(NB_HARM + 1) ||
      impl_->sine_waves.size() < need) {
    return false;
  }
  // The exported bank covers the full 300 s; consume only the first L_S rows.
  std::vector<float> sw(impl_->sine_waves.begin(), impl_->sine_waves.begin() + need);

  // Chunk only when requested AND the mel exceeds one chunk; otherwise the
  // whole-sequence path (which is also what debug capture expects) runs.
  if (impl_->chunk_mel > 0 && T_MEL > impl_->chunk_mel) {
    return vocode_chunked(mel, impl_->rand_ini, sw, audio, oom);
  }
  return vocode(mel, impl_->rand_ini, sw, audio, debug, oom);
}

}  // namespace velum::hift
