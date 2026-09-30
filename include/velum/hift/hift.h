#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace velum::hift {

// Human-readable module banner for the CLI (Phase 3: implemented).
std::string module_name();

// Per-stage captures, each stored in the byte layout of the PyTorch reference
// (tests/hift_reference.py): ggml [T,C,N] tensors are read raw, which is the
// torch (1,C,T) row-major layout; host tensors are emitted in the same layout.
// Sizes follow the validation case: mel (1,80,30) -> 14400 samples.
struct HiFTDebug {
  // f0 / source path (host)
  std::vector<float> f0;         // (1, 30)
  std::vector<float> sine_wavs;  // (1, 14400, 9)
  std::vector<float> sine_merge; // (1, 14400)
  std::vector<float> s_stft;     // (1, 18, 3601)

  // main network
  std::vector<float> conv_pre;           // (1, 512, 30)
  std::vector<float> ups_lrelu[3];       // (1, 512/256/128, ...)
  std::vector<float> ups[3];             // (1, 256/128/64, ...)
  std::vector<float> source_downs[3];    // (1, 256/128/64, ...)
  std::vector<float> source_resblocks[3];
  std::vector<float> fusion[3];
  std::vector<std::vector<float>> resblocks; // 9 x (1, ch, ...)
  std::vector<float> post_resblocks[3];
  std::vector<float> reflection_pad;     // (1, 64, 3601)
  std::vector<float> final_lrelu;        // (1, 64, 3601)
  std::vector<float> conv_post;          // (1, 18, 3601)
  std::vector<float> magnitude;          // (1, 9, 3601)
  std::vector<float> phase;              // (1, 9, 3601)

  // ISTFT / output
  std::vector<float> istft;    // (1, 14400) raw ISTFT (pre-clamp)
  std::vector<float> speech;   // (1, 14400) clamped to [-0.99, 0.99]
};

// HiFT vocoder (CausalHiFTGenerator): speech_feat (mel) -> PCM waveform. Runs the
// f0 predictor (float64) and SineGen2/STFT/ISTFT (float32) on the host; the conv
// network (conv_pre + upsample/resblock + conv_post) runs as a single GGML graph
// (CPU this phase). Not the streaming path — whole-sequence (finalize=True).
class HiftVocoder {
 public:
  HiftVocoder();
  ~HiftVocoder();
  HiftVocoder(const HiftVocoder&) = delete;
  HiftVocoder& operator=(const HiftVocoder&) = delete;

  // Load hift.gguf (produced by tools/convert_weights.py). Returns false on any
  // error (missing file, missing tensor); when `oom` is non-null, it is set true
  // iff the weight upload failed to allocate device memory.
  bool load(const std::string& gguf_path, bool* oom = nullptr);

  // Load the SineGen2 fixed source buffers (rand_ini + the full 300 s
  // sine_waves bank) from the asset exported by tests/export_hift_source.py.
  // These are not in hift.gguf — the reference model samples them from an
  // unseeded RNG at construction time, so they are frozen to a file once and
  // consumed verbatim (never regenerated). Must be called before the 3-arg
  // vocode(); the 5-arg vocode() takes explicit buffers instead.
  bool load_source(const std::string& source_path);

  // The buffers loaded by load_source(), for verification (empty until then).
  const std::vector<float>& source_rand_ini() const;
  const std::vector<float>& source_sine_waves() const;

  // mel -> PCM. `mel` is (1, 80, T_mel) numpy row-major (any T_mel); `rand_ini`
  // (1, 9) and `sine_waves` (1, T_mel*480, 9) are the fixed model-internal
  // buffers (consumed verbatim, never regenerated). `audio` is filled with the
  // (1, T_mel*480) output. Returns false if not loaded or an input has the
  // wrong size; when `oom` is non-null it is set true iff the conv-network graph
  // buffer failed to allocate device memory.
  bool vocode(const std::vector<float>& mel,
              const std::vector<float>& rand_ini,
              const std::vector<float>& sine_waves,
              std::vector<float>& audio,
              HiFTDebug* debug,
              bool* oom = nullptr);

  // Production entry point: uses the source buffers loaded by load_source()
  // (slicing the bank to T_mel*480 rows). Equivalent to the 5-arg form called
  // with the loaded rand_ini and the first T_mel*480 rows of the loaded bank.
  // When chunking is enabled (set_chunk_mel) and the mel is longer than one
  // chunk, the conv network is run in overlapping chunks (global source + a
  // single global ISTFT) so the peak graph buffer stays bounded; the output
  // matches whole-sequence inference to float32 round-off (no phase jump at the
  // chunk boundaries — the interior frames use the same inputs, differing only
  // by CUDA GEMM accumulation order).
  bool vocode(const std::vector<float>& mel, std::vector<float>& audio,
              HiFTDebug* debug = nullptr,
              bool* oom = nullptr);

  // Enable chunked inference with at most `frames` mel frames per chunk; 0 (or
  // negative) disables chunking and reverts to whole-sequence inference. The
  // whole-sequence path is used automatically when the mel fits in one chunk.
  void set_chunk_mel(int frames);

  // Estimate the conv-network graph buffer size, in bytes, for a mel of `t_mel`
  // frames, WITHOUT allocating it (builds the graph in a no_alloc scratch ctx
  // and probes the graph allocator's peak via ggml_gallocr_reserve_n_size).
  // Returns 0 if not loaded or on failure. The peak grows roughly linearly in
  // T_mel; with buffer reuse it is no longer the VRAM bottleneck it was under
  // the static allocator (~6.8 GiB for a single segment).
  size_t estimate_graph_bytes(int t_mel) const;

 private:
  // Chunked vocode: computes f0 + the source excitation once over the whole mel
  // (phase-continuous, so chunk boundaries have no phase jump), then runs the
  // conv network on overlapping mel/source chunks and assembles magnitude/phase
  // for a single global ISTFT.
  bool vocode_chunked(const std::vector<float>& mel,
                      const std::vector<float>& rand_ini,
                      const std::vector<float>& sine_waves,
                      std::vector<float>& audio, bool* oom);

  struct Impl;
  Impl* impl_;
};

}  // namespace velum::hift
