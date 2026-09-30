#include "velum/pipeline/pipeline.h"

#include "velum/flow/flow.h"
#include "velum/hift/hift.h"
#include "velum/llm/llm.h"
#include "velum/llm/tokenizer.h"

#include <cstdio>

namespace velum::pipeline {

namespace {

std::vector<int> to_int(const std::vector<int32_t>& v) {
  return std::vector<int>(v.begin(), v.end());
}

std::vector<int32_t> to_i32(const std::vector<int>& v) {
  return std::vector<int32_t>(v.begin(), v.end());
}

}  // namespace

struct Pipeline::Impl {
  velum::llm::LLM llm;
  velum::llm::Qwen2Tokenizer tokenizer;
  velum::flow::FlowDecoder flow;
  velum::hift::HiftVocoder hift;
  bool llm_loaded = false;
  bool vocoder_loaded = false;
  int hift_chunk_mel = 0;  // 0 = whole-sequence (chunking disabled)
};

Pipeline::Pipeline() : impl_(new Impl()) {}
Pipeline::~Pipeline() = default;

Status Pipeline::load_llm(const std::string& llm_gguf, const std::string& tokenizer_dir) {
  if (!impl_->tokenizer.load(tokenizer_dir)) {
    std::fprintf(stderr, "pipeline: tokenizer load failed (%s)\n", tokenizer_dir.c_str());
    return Status::kError;
  }
  bool oom = false;
  if (!impl_->llm.load(llm_gguf, &oom)) {
    std::fprintf(stderr, "pipeline: LLM load failed (%s)\n", llm_gguf.c_str());
    return oom ? Status::kOutOfMemory : Status::kError;
  }
  impl_->llm_loaded = true;
  return Status::kOk;
}

Status Pipeline::generate_tokens(const std::string& instruct, const std::string& text,
                                 unsigned seed, std::vector<int32_t>& tokens) {
  if (!impl_->llm_loaded) {
    std::fprintf(stderr, "pipeline: generate_tokens before load_llm\n");
    return Status::kError;
  }

  // Reset the LLM's autoregressive state (KV cache + position) from any prior
  // segment. The weights and backend stay resident for the whole Phase 1; only
  // the per-synthesis inference state is cleared between segments.
  impl_->llm.reset();

  // 1. Tokenize prompt text (instruct) + target text, concat.
  const std::vector<int32_t> prompt_text_tok = impl_->tokenizer.encode(instruct);
  const std::vector<int32_t> text_tok = impl_->tokenizer.encode(text);
  std::vector<int32_t> text_all = prompt_text_tok;
  text_all.insert(text_all.end(), text_tok.begin(), text_tok.end());

  // 2. Assemble lm_input = [sos; embed_tokens(text_all); task_id; (empty)].
  //    (instruct2 mode: the LLM's prompt-speech-token block is empty.)
  std::vector<float> lm_input;
  int L = 0;
  if (!impl_->llm.build_lm_input(to_int(text_all), /*prompt_speech_token=*/{},
                                 lm_input, &L)) {
    std::fprintf(stderr, "pipeline: build_lm_input failed\n");
    return Status::kError;
  }

  // 3. Generate speech tokens (min/max from the reference: 2x / 20x text len).
  const int min_len = 2 * (int)text_tok.size();
  const int max_len = 20 * (int)text_tok.size();
  velum::llm::GenerationResult gen;
  bool oom = false;
  if (!impl_->llm.generate(lm_input, L, min_len, max_len, seed, &gen, &oom)) {
    std::fprintf(stderr, "pipeline: LLM generate failed\n");
    return oom ? Status::kOutOfMemory : Status::kError;
  }
  tokens = to_i32(gen.tokens);
  return Status::kOk;
}

void Pipeline::release_llm() {
  impl_->llm.release();
  impl_->llm_loaded = false;
}

Status Pipeline::load_vocoder(const std::string& flow_gguf, const std::string& hift_gguf,
                              const std::string& hift_source_bin,
                              const std::string& flow_noise_bin) {
  bool oom = false;
  if (!impl_->flow.load(flow_gguf, &oom)) {
    std::fprintf(stderr, "pipeline: Flow load failed (%s)\n", flow_gguf.c_str());
    return oom ? Status::kOutOfMemory : Status::kError;
  }
  if (!impl_->flow.load_noise(flow_noise_bin)) {
    std::fprintf(stderr, "pipeline: Flow noise load failed (%s)\n", flow_noise_bin.c_str());
    return Status::kError;
  }
  if (!impl_->hift.load(hift_gguf, &oom)) {
    std::fprintf(stderr, "pipeline: HiFT load failed (%s)\n", hift_gguf.c_str());
    return oom ? Status::kOutOfMemory : Status::kError;
  }
  if (!impl_->hift.load_source(hift_source_bin)) {
    std::fprintf(stderr, "pipeline: HiFT source load failed (%s)\n", hift_source_bin.c_str());
    return Status::kError;
  }
  impl_->vocoder_loaded = true;
  return Status::kOk;
}

Status Pipeline::check_segments_fit(const std::vector<std::vector<int32_t>>& tokens,
                                    const PromptFeatures& prompt) {
  if (!impl_->vocoder_loaded) {
    std::fprintf(stderr, "pipeline: check_segments_fit before load_vocoder\n");
    return Status::kError;
  }

  size_t free = 0;
  if (!impl_->flow.free_device_memory(&free)) {
    // CPU backend (or no device-memory reporting): no fixed VRAM limit to gate.
    return Status::kOk;
  }

  // HiFT runs chunked (set_hift_chunk_mel), so its peak is a single chunk's graph
  // (bounded, constant) rather than the whole mel. Verify that chunk fits once —
  // it is the only HiFT VRAM term now that the per-chunk buffer is freed between
  // chunks (Flow's DiT graph is freed before HiFT runs, so the two never coexist).
  if (impl_->hift_chunk_mel > 0) {
    const size_t hift_need = impl_->hift.estimate_graph_bytes(impl_->hift_chunk_mel);
    if (hift_need == 0) {
      std::fprintf(stderr, "pipeline: failed to estimate HiFT chunk graph size\n");
      return Status::kError;
    }
    if (hift_need > free) {
      std::fprintf(stderr,
        "velum: out of memory: HiFT chunk graph needs %.1f MiB but only %.1f MiB "
        "free; pass a smaller --hift-chunk-mel or free the GPU\n",
        (double)hift_need / (1024.0 * 1024.0), (double)free / (1024.0 * 1024.0));
      return Status::kOutOfMemory;
    }
  }

  // Flow is the remaining length-proportional bottleneck: its DiT graph's T×T
  // attention scores grow quadratically in the speech-token count, so this is
  // the check that caps the max segment.
  const int P = (int)prompt.prompt_tokens.size();
  for (size_t i = 0; i < tokens.size(); i++) {
    const size_t need = impl_->flow.estimate_dit_bytes(P, (int)tokens[i].size());
    if (need == 0) {
      std::fprintf(stderr, "pipeline: failed to estimate DiT graph size for segment %zu\n",
                   i + 1);
      return Status::kError;
    }
    if (need > free) {
      std::fprintf(stderr,
        "velum: out of memory: segment %zu too long: flow DiT graph needs %.1f MiB "
        "but only %.1f MiB free; split this segment into shorter pieces\n",
        i + 1, (double)need / (1024.0 * 1024.0), (double)free / (1024.0 * 1024.0));
      return Status::kOutOfMemory;
    }
  }
  return Status::kOk;
}

void Pipeline::set_hift_chunk_mel(int frames) {
  impl_->hift_chunk_mel = frames < 0 ? 0 : frames;
  impl_->hift.set_chunk_mel(impl_->hift_chunk_mel);
}

Status Pipeline::decode(const std::vector<int32_t>& tokens, const PromptFeatures& prompt,
                        std::vector<float>& audio, std::vector<float>& mel) {
  if (!impl_->vocoder_loaded) {
    std::fprintf(stderr, "pipeline: decode before load_vocoder\n");
    return Status::kError;
  }

  bool oom = false;

  // Flow: speech tokens -> mel (prompt token + matcha mel + spk embedding).
  if (!impl_->flow.infer(prompt.prompt_tokens, tokens, prompt.prompt_feat,
                         prompt.spk_embedding, mel, nullptr, &oom)) {
    std::fprintf(stderr, "pipeline: Flow infer failed\n");
    return oom ? Status::kOutOfMemory : Status::kError;
  }

  // HiFT: mel -> PCM.
  if (!impl_->hift.vocode(mel, audio, nullptr, &oom)) {
    std::fprintf(stderr, "pipeline: HiFT vocode failed\n");
    return oom ? Status::kOutOfMemory : Status::kError;
  }
  return Status::kOk;
}

}  // namespace velum::pipeline
