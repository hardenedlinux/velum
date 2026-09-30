# Upstream CosyVoice3 reference (Velum implementation dependencies)

This document is the consolidated record of upstream CosyVoice facts that Velum's
implementation actually depends on. It exists so that future work that touches
upstream behavior starts **here** instead of re-reading the CosyVoice source; only
facts *not* covered here are fetched from source, and any new fact read from source
must be added back to this file.

Every fact below was read from the CosyVoice repository at commit
`074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc` (abbreviated **`074ca6dc`** below), the
revision Velum's golden references and weight conversion target. Paths are relative
to the CosyVoice repo root. "Velum" notes give the corresponding implementation
location in this repo.

Model/version scope: Velum reimplements **CosyVoice3** (Qwen2-0.5B LLM + Flow DiT +
HiFT vocoder). The CosyVoice2 facts are recorded only where the two differ in a way
that matters to how Velum streams/chunks.

---

## 1. Text tokenizer: base vocab and special tokens

**Upstream** (`cosyvoice/tokenizer/tokenizer.py`):

- The text tokenizer is a HuggingFace `AutoTokenizer.from_pretrained(token_path)`
  (Qwen2) with `add_special_tokens(...)`.
- `CosyVoice2Tokenizer` (`tokenizer.py:239-256`) adds:
  `eos_token = pad_token = <|endoftext|>`, and `additional_special_tokens` =
  `<|im_start|>`, `<|im_end|>`, `<|endofprompt|>`, `[breath]`, `<strong>`,
  `</strong>`, `[noise]`, `[laughter]`, `[cough]`, `[clucking]`, `[accent]`,
  `[quick_breath]`, `<laughter>`, `</laughter>`, `[hissing]`, `[sigh]`,
  `[vocalized-noise]`, `[lipsmack]`, `[mn]`.
- `CosyVoice3Tokenizer` (`tokenizer.py:272-...`, subclasses `CosyVoice2Tokenizer`)
  adds the same list **plus** `<|endofsystem|>` and a large set of English phoneme
  markers (`[AA]`, `[AE]`, `[ZH]`, …) and pinyin markers (`[a]`, `[ian]`, `[ià]`,
  `[ǜ]`, …).

**Velum**: the committed tokenizer data in `data/tokenizer/` is the Qwen2-0.5B base
vocab (`vocab.tsv`, 151643 entries) plus CosyVoice3's special tokens
(`added_tokens.tsv`, 281 entries, ids `151643..151923`), produced by
`tools/export_tokenizer.py`. `TEXT_VOCAB = 151936` in `src/llm/internal.h:26` is the
full Qwen2 `embed_tokens` row count (Qwen2's `vocab_size`), not the number of ids the
CosyVoice3 tokenizer actually emits. Provenance and input/output hashes are recorded
in `data/tokenizer/README.md`. Text is tokenized **verbatim** — no text
normalization, sentence splitting, or pinyin conversion (see
`docs/annotation-syntax.md`).

---

## 2. `instruct_list` (the instruction presets)

**Upstream** (`cosyvoice/utils/common.py:28-53`): `instruct_list` is a fixed list of
26 instruction strings, every one of the form

```
You are a helpful assistant. <指令><|endofprompt|>
```

covering the dialects/languages (广东话, 东北话, 甘肃话, 贵州话, 河南话, 湖北话,
湖南话, 江西话, 闽南话, 宁夏话, 山西话, 陕西话, 山东话, 上海话, 四川话, 天津话,
云南话) plus prosody/style presets (loudly, softly, slow, fast, happy, sad, angry,
小猪佩奇风格, 机器人).

**Velum**: `wrap_instruct` in `src/cli/main.cpp:215-236` hardcodes exactly that
wrapper — it prepends `"You are a helpful assistant. "` and appends
`"<|endofprompt|>"` around a user-supplied instruction *body*. The CLI default body
is `"请用普通话表达。"` (`main.cpp:29`). Velum does not ship the 26-entry list; it
supports arbitrary bodies with the fixed prefix/suffix, and errors if the caller
already embedded the prefix or `<|endofprompt|>`.

---

## 3. Frontend modes (instruct / zero-shot / cross-lingual)

**Upstream** (`cosyvoice/cli/frontend.py`). All frontends return a `model_input`
dict. The keys decide what each downstream stage consumes:

| key | consumer | meaning |
|---|---|---|
| `text` / `text_len` | LLM | target text tokens |
| `prompt_text` / `prompt_text_len` | LLM | prompt/instruction text tokens |
| `llm_embedding` | LLM | speaker embedding fed into the LLM input |
| `llm_prompt_speech_token` / `_len` | LLM | prompt audio's speech tokens fed into the LLM input |
| `flow_embedding` | Flow | speaker embedding |
| `flow_prompt_speech_token` / `_len` | Flow | prompt speech tokens (Flow prompt) |
| `prompt_speech_feat` / `_len` | Flow | matcha 80-bin mel of the prompt audio |

The modes differ only in which of these keys are present:

- `frontend_sft` (`frontend.py:162`) — fixed speaker via `spk2info`; sets `text`,
  `llm_embedding`, `flow_embedding` (both = the registered speaker embedding).
- `frontend_zero_shot` (`frontend.py:168`) — voice cloning; sets `prompt_text` +
  `text`, `llm_prompt_speech_token` = `flow_prompt_speech_token` = prompt speech
  tokens, `prompt_speech_feat`, and `llm_embedding` = `flow_embedding` = campplus
  embedding. Also forces `speech_feat_len == 2 * speech_token_len` (the 2×
  token→mel ratio).
- `frontend_cross_lingual` (`frontend.py:191`) — `frontend_zero_shot` then
  **deletes** `prompt_text`, `prompt_text_len`, `llm_prompt_speech_token`,
  `llm_prompt_speech_token_len`: the LLM sees *only* the target text (no prompt),
  while the Flow still sees the prompt features.
- `frontend_instruct` (`frontend.py:200`) — `frontend_sft` then **deletes**
  `llm_embedding` (comment: "information leakage"), and sets `prompt_text` to the
  instruction text.
- `frontend_instruct2` (`frontend.py:209`) — `frontend_zero_shot(tts_text,
  instruct_text, prompt_wav, ...)` then **deletes** `llm_prompt_speech_token` +
  `_len`: the LLM sees `prompt_text = instruct_text` + target text with **no** prompt
  speech tokens (but keeps `llm_embedding`); the Flow still sees the prompt features.
- `frontend_vc` (`frontend.py:215`) — voice conversion; `source_speech_token` +
  prompt features.

Token extraction helpers (all in `frontend.py`): `_extract_text_token` (`:78`,
`tokenizer.encode(text, allowed_special=...)`), `_extract_speech_token` (`:95`,
whisper log-mel + ONNX, asserts ≤30 s), `_extract_spk_embedding` (`:108`, kaldi
fbank + campplus), `_extract_speech_feat` (`:120`, matcha mel @24 kHz).

**Velum**: wires the instruction-following flow (see
`src/pipeline/pipeline.h:54-58` and `src/pipeline/pipeline.cpp:63-77`):
`generate_tokens` tokenizes `prompt_text` (the wrapped instruction) + `text`,
concatenates, and calls `build_lm_input` with an **empty** `prompt_speech_token`
block — i.e. the LLM sees `[instruct_text ‖ text]` with no prompt speech tokens and
no speaker embedding. The Flow consumes the prompt speech tokens + matcha mel +
campplus embedding via `PromptFeatures` (`pipeline.h:23-30`), which are pre-extracted
to disk by `tests/extract_prompt_features.py` (Velum never runs the ONNX/campplus
frontend itself — see `docs/missing-features.md`).

---

## 4. LLM input concatenation order and token ids

**Upstream** (`cosyvoice/llm/llm.py`):

- `speech_token_size = 6561` (config `speech_token_size: 6561`).
- `TransformerLM` (CosyVoice2 backbone): `sos = 0`, `task_id = 1`,
  `eos_token = speech_token_size` (`llm.py:61-63`); `llm_decoder = Linear(...,
  speech_token_size + 1)` (`:66`); `speech_embedding = Embedding(speech_token_size,
  …)` (`:75`).
- `inference` (`llm.py:173-...`): `text = torch.concat([prompt_text, text], dim=1)`
  (`:178`), then
  `lm_input = torch.concat([sos_emb, embedding, text, task_id_emb,
  prompt_speech_token_emb], dim=1)` (`:200`). The `embedding` slot is the (normalized
  + affine-projected) speaker embedding, and is a zero-width tensor when the frontend
  deleted `llm_embedding` (instruct); the `prompt_speech_token_emb` slot is zero-width
  when deleted (instruct / instruct2 / cross-lingual).
- Length bounds: `min_len = (text_len - prompt_text_len) * 2`,
  `max_len = (text_len - prompt_text_len) * 20` (`llm.py:203-204`), with
  `sampling = 25` (`:173-174`).
- CosyVoice3 path (`Qwen2LM`): text is embedded by the Qwen2 backbone's
  `embed_tokens` (`llm.py:474-476`); a hardcoded assert requires the
  `<|endofprompt|>` token id `151646` to be present in the concatenated text
  (`llm.py:478-479`); `sos_emb` / `task_id_emb` are looked up from `speech_embedding`
  (`:483-484`).

**Velum** (`src/llm/internal.h` + `src/llm/llm.cpp`): `build_lm_input`
(`llm.cpp:86-96`) assembles

```
lm_input = [sos; embed_tokens(text_tokens); task_id; speech_embedding(prompt_speech_token)]
```

where `text_tokens` is already `concat([prompt_text, text])`. Constants:
`HIDDEN = 896` (`internal.h:18`), `SPEECH_VOCAB = 6761` (`:25`), `TEXT_VOCAB = 151936`
(`:26`), `SOS_TOKEN = 6561` (`:33`), `TASK_ID_TOKEN = 6563` (`:34`). The generation
length bounds and `sampling` mirror the upstream (`2×`/`20×` text length,
`ras_sampling`; `src/pipeline/pipeline.cpp:80-81`, `src/llm/llm.cpp:92-96`).

Divergence worth noting: Velum's `lm_input` has **no** speaker-embedding slot
(upstream `embedding` between `sos` and `text` is absent), so its prefill matches the
upstream "empty `llm_embedding`" variant even though the wired CLI flow is labeled
`instruct2`. This is deliberate in Velum's current wiring; change it only together
with the frontend-mode semantics in §3.

---

## 5. Flow: token→mel framing and pre-lookahead

**Upstream**:

- Config (`examples/libritts/cosyvoice3/conf/cosyvoice3.yaml`): `sample_rate: 24000`,
  `token_frame_rate: 25` (25 speech tokens/s), `token_mel_ratio: 2` (mel frame rate
  = 50 Hz), `chunk_size: 25` (streaming chunk, in tokens),
  `num_decoding_left_chunks: -1` (use all left context).
- `cosyvoice/flow/flow.py`: `input_frame_rate = 50` (`:32`),
  `token_mel_ratio = 2` (`:158-159`), `pre_lookahead_len = 3` (`:158-159`).
  The streaming path drops the last `pre_lookahead_len` tokens and runs with a
  lookahead context (`flow.py:257-261`); the pre-lookahead layer carries the 3-frame
  context (`flow.py:394`). `static_chunk_size = chunk_size * token_mel_ratio` (= 50
  mel frames) (`config` line 74; `flow.py:200,427-428`).

**Velum** (`src/flow/internal.h`): `TOKEN_MEL_RATIO = 2` (`:29`),
`PRE_LOOKAHEAD = 3` (`:28`), `NOISE_MAX_FRAMES = 15000` (`:41`). Velum runs the
**whole-sequence** (`finalize=True`) Flow path — `MEL_T = (prompt_tokens + tokens) *
2` (`src/flow/flow.cpp:113`) — it does not implement Flow's streaming/chunked path
(that is an explicit non-goal; the length gate is the Flow DiT graph, see
`src/pipeline/pipeline.h:99-104`).

---

## 6. HiFT: vocoder architecture constants

**Upstream** (`cosyvoice/hifigan/generator.py` + config):

- `CausalHiFTGenerator` (`generator.py:572`); `conv_pre_look_right = 4`
  (`generator.py:595`).
- Config (`cosyvoice3.yaml`): `in_channels: 80`, `base_channels: 512`,
  `nb_harmonics: 8`, `upsample_rates: [8, 5, 3]`, `upsample_kernel_sizes:
  [16, 11, 7]`, `istft_params { n_fft: 16, hop_len: 4 }`,
  `resblock_kernel_sizes: [3, 7, 11]`, `resblock_dilation_sizes: [[1,3,5]×3]`,
  `source_resblock_kernel_sizes: [7, 7, 11]`,
  `source_resblock_dilation_sizes: [[1,3,5]×3]`, `lrelu_slope: 0.1`,
  `audio_limit: 0.99`, `conv_pre_look_right: 4`, f0 predictor =
  `CausalConvRNNF0Predictor` (cond_channels 512).

**Velum** (`src/hift/internal.h`) mirrors these 1:1:
`IN_CH = 80` (`:18`), `BASE_CH = 512` (`:19`), `NB_HARM = 8` (`:20`),
`NUM_UPS = 3` (`:25`), `UPSAMPLE_RATES = {8,5,3}` (`:26`),
`UPSAMPLE_KERNELS = {16,11,7}` (`:27`), `ISTFT_N_FFT = 16` (`:28`),
`ISTFT_HOP = 4` (`:29`), `N_BINS = 9` (`:30`), `OUT_CH = 18` (`:31`),
`RESBLOCK_KERNELS = {3,7,11}` (`:33`), `RESBLOCK_DILATIONS = {1,3,5}` (`:34`),
`SRC_DOWN_KERNELS = {30,6,1}` (`:58`), `SRC_DOWN_STRIDES = {15,3,1}` (`:59`),
`CONV_PRE_LOOK_RIGHT = 4` (`:39`), `LRELU_SLOPE = 0.1` (`:37`),
`AUDIO_LIMIT = 0.99` (`:38`), `TOTAL_SCALE = 8*5*3*4 = 480` (`:40`),
`SINE_MAX_SAMPLES = 300 * 24000` (`:47`). The f0 predictor runs in float64 on the
host; the SineGen2 source and STFT/ISTFT are float32 (`src/hift/internal.h:155-166`).

---

## 7. Streaming / chunking: CosyVoice2 cache+window vs CosyVoice3 mel-concat

This is the section that disambiguates the "chunk length / overlap / cache length /
fade-in-out window" facts, because the two upstream model classes do it differently.

**Upstream — CosyVoice2Model** (`cosyvoice/cli/model.py:245-267`): streaming is a
cache + cross-fade design: `token_hop_len = 25`, `token_max_hop_len = 4 * 25 = 100`,
`stream_scale_factor = 2`, `mel_cache_len = 8`, `source_cache_len = 8 * 480 = 3840`,
`speech_window = np.hamming(2 * source_cache_len)` (= 7680). Chunk boundaries are
blended with `fade_in_out` (`cosyvoice/utils/common.py:170`): the overlap is
`window/2`, and the first half of the incoming mel is cross-faded with the last half
of the outgoing mel.

**Upstream — CosyVoice3Model** (`cosyvoice/cli/model.py:397-...`): has its **own**
`__init__` (`:399`) that does *not* call `super().__init__`, so it does **not** set
`mel_cache_len` / `source_cache_len` / `speech_window`. It keeps
`token_hop_len = 25` (`:410`), `token_max_hop_len = 100` (`:412`),
`stream_scale_factor = 2` (`:413`), and a `silent_tokens = [1, 2, 28, 29, 55, 248,
494, 2241, 2242, 2322, 2323]` list (`:421`). Its `token2wav` (`:425`) concatenates
the new Flow mel onto a running mel cache and trims by `token_offset * 2` on the
input side and `speech_offset` on the output side — no explicit hamming fade window.

The vocoder's causal-conv handling in `generator.py` (relevant to how Velum pads):
`decode(x, s, finalize)` (`generator.py:672`) — when `finalize=False`, `conv_pre` runs
causally and the output is trimmed by `prod(upsample_rates) * conv_pre_look_right`,
and after the ISTFT by `prod(upsample_rates) * hop_len` (`generator.py:708-709`);
`inference(speech_feat, finalize)` (`generator.py:714`) drops the trailing
`causal_padding` mel frames on the non-finalize path (`generator.py:725`).

**Velum**: follows the **CosyVoice3** route, not CosyVoice2 — there is no
`fade_in_out` hamming window in Velum. Instead (`src/hift/hift.cpp`):
`vocode_chunked` computes the f0 + SineGen2 source **once over the whole mel**
(phase-continuous, so chunk boundaries have no phase jump), then runs the conv
network on overlapping mel/source chunks and assembles magnitude/phase for a single
global ISTFT. The chunk overlap constants are Velum's own: `CHUNK_LEFT_CTX = 32` and
`CHUNK_RIGHT_CTX = 8` mel frames (`hift.cpp:27-28`), with `STFT_PER_MEL =
TOTAL_SCALE / ISTFT_HOP = 120` (`hift.cpp:31`). Chunk size is user-settable via
`set_chunk_mel` (`include/velum/hift/hift.h:100`) / `--hift-chunk-mel` (CLI default
100 frames = 2 s). The result matches whole-sequence inference to float32 round-off
(no byte-identical guarantee — CUDA GEMM accumulation order differs with chunk tensor
shapes).

---

## 8. Config-level model sizes

**Upstream** (`cosyvoice3.yaml`): `speech_token_size: 6561`, `llm_input_size: 896`,
`llm_output_size: 896`, `spk_embed_dim: 192`, `sample_rate: 24000`. The DiT is
`dim 1024 / depth 22 / heads 16 / dim_head 64`; the Flow CFM is
`inference_cfg_rate: 0.7` (Euler solver).

**Velum**: `HIDDEN = 896` (`src/llm/internal.h:18`), `SPEECH_VOCAB = 6761`
(`:25`, = 6561 + 200 stop tokens), spk embedding 192 (`include/velum/pipeline/pipeline.h:29`,
`src/cli/main.cpp:467-468`), DiT depth 22 (the `22 x (2, 24, 1024)` block captures in
`include/velum/flow/flow.h:28`).
