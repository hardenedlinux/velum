#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace velum::pipeline {

// Pre-extracted prompt-side features. These come from the deferred Python-only
// components (speech tokenizer, campplus, matcha mel), written to disk by
// tests/extract_prompt_features.py (same binary layout the acceptance gate uses
// under wavs/flow_inputs/). The C++ pipeline reads them verbatim — it never
// runs the ONNX frontend or matcha itself.
// Outcome of a pipeline step. The numeric value doubles as the process exit code
// (see README "Exit codes"): 0 = success, 1 = other error, 3 = out of memory.
enum class Status {
  kOk = 0,
  kError = 1,
  kOutOfMemory = 3,
};

struct PromptFeatures {
  // Flow prompt speech token (the prompt audio's speech-token sequence), (P,) int32.
  std::vector<int32_t> prompt_tokens;
  // Flow prompt_feat: matcha 80-bin mel of the prompt audio, (mel_len1*80,) float32.
  std::vector<float> prompt_feat;
  // campplus speaker embedding, (192,) float32.
  std::vector<float> spk_embedding;
};

// Top-level CosyVoice3 orchestration: Qwen2Tokenizer -> LLM (generate speech
// tokens) -> Flow (token->mel) -> HiFT (mel->PCM). All three decoder networks run
// on GGML; every weight (LLM, Flow, HiFT) and both fixed buffers are loaded
// exactly once per invocation.
//
// Synthesis is split into two *phases* so the LLM (2.4 GiB of weights) and the
// Flow decoder's DiT compute graph (transient, grows with text length) never
// share the GPU — they do not fit an 8 GiB card together. Phase 2 has two
// sequence-length-proportional peaks — the Flow DiT graph and the HiFT vocoder
// graph (its weights are ~0.08 GiB); both run through the ggml graph allocator
// (topological buffer reuse), so their peaks are a small fraction of the static
// sum, and HiFT additionally runs chunked to bound its peak.
//
//   Phase 1 (LLM): load_llm() loads the LLM + tokenizer once; generate_tokens()
//     is called once per segment — only the LLM's KV cache / position is reset
//     between segments (no weight reload) — and release_llm() frees the LLM.
//   Phase 2 (vocoder): load_vocoder() loads Flow + HiFT once; decode() turns each
//     segment's speech tokens into PCM audio.
//
// Peak VRAM therefore matches the original release-and-reload design (the LLM
// and the Flow DiT graph are never resident at the same time) while removing the
// per-segment 2.4 GiB weight re-read.
//
// Mode note: this wires the instruction-following (instruct2) flow — the LLM's
// lm_input uses an *empty* prompt-speech-token block (as frontend_instruct2 does),
// while the Flow consumes the prompt's speech token + matcha mel + speaker
// embedding. The voice-cloning branch (LLM prompt_speech_token != empty) is the
// same build_lm_input path with a non-empty vector, already verified in Phase 2.
class Pipeline {
 public:
  Pipeline();
  ~Pipeline();

  Pipeline(const Pipeline&) = delete;
  Pipeline& operator=(const Pipeline&) = delete;

  // --- Phase 1: LLM (speech-token generation) ---

  // Load the tokenizer data dir and the LLM gguf. Returns kOutOfMemory when the
  // LLM weight upload fails to allocate device memory, kError on other failure.
  Status load_llm(const std::string& llm_gguf, const std::string& tokenizer_dir);

  // Generate speech tokens for one text in the prompt's voice. `instruct` is the
  // full LLM text prompt (must contain <|endofprompt|>); `seed` drives the LLM
  // sampling RNG. The LLM's weights stay resident across calls; only its
  // autoregressive state (KV cache + position) is reset at the start of each
  // call, so multiple segments are generated back-to-back without reloading
  // weights. Returns kOutOfMemory when a prefill/decode graph fails to allocate.
  Status generate_tokens(const std::string& instruct, const std::string& text,
                         unsigned seed, std::vector<int32_t>& tokens);

  // Free the LLM weights + backend, ending Phase 1. Must precede load_vocoder().
  void release_llm();

  // --- Phase 2: vocoder (token -> mel -> PCM) ---

  // Load the Flow + HiFT ggufs and the two fixed-asset buffers (HiFT SineGen2
  // source + Flow CFM noise). Returns kOutOfMemory when a weight upload fails to
  // allocate device memory, kError on other failure.
  Status load_vocoder(const std::string& flow_gguf, const std::string& hift_gguf,
                      const std::string& hift_source_bin,
                      const std::string& flow_noise_bin);

  // Pre-flight VRAM check over a whole batch of segments, run after
  // load_vocoder() and before the first decode(). Two gates, both against the
  // backend's free device memory: (1) the HiFT chunk graph (bounded — a single
  // chunk's graph, constant across segments; only when chunking is enabled), and
  // (2) the Flow DiT compute-graph size per segment, estimated from its
  // speech-token count. Both are the graph allocator's actual peak buffer sizes
  // (ggml_gallocr_reserve_n_size), so they stay accurate as the model structure
  // or allocation strategy changes. Flow is the length-proportional gate: its
  // T×T attention scores grow quadratically, capping segments at ~135 s on an
  // 8 GiB card. Fails before any audio is produced, printing a message (segment
  // index, stage, bytes needed vs free) and returning kOutOfMemory when a
  // segment is too long ("split this segment into shorter pieces"). A no-op
  // returning kOk on a CPU backend, which has no fixed VRAM limit.
  Status check_segments_fit(const std::vector<std::vector<int32_t>>& tokens,
                            const PromptFeatures& prompt);

  // Decode one segment's speech tokens to PCM float32 @ 24 kHz (`audio`) and the
  // Flow mel (`mel`, 80*OUT_FRAMES row-major). Returns kOutOfMemory when a Flow
  // or HiFT graph buffer fails to allocate, kError on other failure.
  Status decode(const std::vector<int32_t>& tokens, const PromptFeatures& prompt,
                std::vector<float>& audio, std::vector<float>& mel);

  // Set the HiFT conv-network chunk size (mel frames per chunk) used by decode().
  // 0 disables chunking (whole-sequence inference). Set before decode() (typically
  // right after load_vocoder()). Chunking bounds the HiFT graph-buffer peak so it
  // is no longer a VRAM bottleneck; the default is chosen safe for an 8 GiB card.
  void set_hift_chunk_mel(int frames);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace velum::pipeline
