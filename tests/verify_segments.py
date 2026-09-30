#!/usr/bin/env python3
"""End-to-end segmented-input check: `velum --segments-file`.

Runs the full C++ CLI on a 3-segment `--segments-file` JSON array with a
distinct instruction per segment (the per-sentence instruct path) and per-segment
`gap_after_ms` overrides, and verifies:

  1. the concatenated output wav exists and is non-empty;
  2. each per-segment wav (`--segments-dir`/segment_001..003.wav) exists;
  3. the concatenated duration is exactly the sum of the per-segment durations
     plus the per-segment gaps (each segment's `gap_after_ms` when present, else
     the global `--segment-gap-ms`; the last segment's value is ignored).

It also checks that the instruction *wrapper* rejects a caller-supplied prefix
or `<|endofprompt|>` with a nonzero exit (Velum adds both itself), and — when
the CLI is running on a CUDA backend — that a very long input exits with code 3
(out of memory) and a clear `velum: out of memory:` diagnostic on stderr rather
than crashing inside ggml.

Needs the `models` target (llm/flow/hift gguf) and the build-tree assets
(tokenizer, prompt bundle, RNG buffers) — the same prerequisites as the other
numerical ctests. This script is stdlib-only (json/os/subprocess/wave) so it
runs under the repo's `.venv` python without extra deps.

Usage (via ctest, see CMakeLists.txt):
    VELUM_BIN=build/velum VELUM_BUILD_DIR=build \
        .venv/bin/python tests/verify_segments.py
"""

import json
import os
import subprocess
import sys
import tempfile
import wave

ROOT = os.environ.get(
    "VELUM_SOURCE_DIR",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BUILD = os.environ.get("VELUM_BUILD_DIR", os.path.join(ROOT, "build"))
BIN = os.environ.get("VELUM_BIN", os.path.join(BUILD, "velum"))

SAMPLE_RATE = 24000
GAP_MS = 200
GAP_SAMPLES = GAP_MS * SAMPLE_RATE // 1000  # 4800

# Three segments. The per-segment "instruct" values are instruction *bodies*
# drawn from the upstream presets (cosyvoice/utils/common.py instruct_list);
# Velum adds the "You are a helpful assistant. " prefix and <|endofprompt|>.
# The third segment omits "instruct" to exercise the fallback to --instruct.
# "gap_after_ms" overrides the global gap for the segment it follows (and is
# ignored on the last segment). Expected trailing gaps: seg1 -> 300 ms,
# seg2 -> default 200 ms, seg3 -> ignored (1000 ms is NOT applied).
SEGMENTS = [
    {"text": "欢迎来到我们的节目。", "instruct": "请用广东话表达。", "gap_after_ms": 300},
    {"text": "今天我们聊聊天气情况。", "instruct": "请非常开心地说一句话。"},
    {"text": "感谢收听，我们下次再见。", "gap_after_ms": 1000},
]

# Fallback instruction body for segments without their own "instruct"
# (Velum's default instruction body).
DEFAULT_INSTRUCT = "请用普通话表达。"

# A very long single text, long enough that a CUDA run cannot fit its LLM prefill
# graph (or its Flow DiT graph) in VRAM — it must exit with code 3 (out of
# memory) rather than crashing inside ggml.
LONG_TEXT = "欢迎来到我们的节目，今天我们聊聊天气情况。" * 200


def wav_frames(path):
    with wave.open(path, "rb") as w:
        return w.getnframes()


def run_expect_fail(args, needle):
    """Run velum expecting a nonzero exit and `needle` in stderr."""
    proc = subprocess.run([BIN] + args, capture_output=True, text=True)
    assert proc.returncode != 0, (
        f"expected nonzero exit for {args!r}, got {proc.returncode}")
    assert needle in proc.stderr, (
        f"expected {needle!r} in stderr, got: {proc.stderr}")
    print(f"ok: rejected with nonzero exit ({needle!r})", flush=True)


def gap_samples(i):
    """Trailing-silence samples after segment i (0 = last segment, ignored)."""
    if i == len(SEGMENTS) - 1:
        return 0  # the last segment's gap_after_ms is ignored
    ms = SEGMENTS[i].get("gap_after_ms", GAP_MS)
    return ms * SAMPLE_RATE // 1000


def main():
    llm = os.path.join(ROOT, "models", "llm.gguf")
    flow = os.path.join(ROOT, "models", "flow.gguf")
    hift = os.path.join(ROOT, "models", "hift.gguf")
    for p in (BIN, llm, flow, hift):
        if not os.path.exists(p):
            sys.exit(f"{p} not found; run `cmake --build build --target models` first")

    hift_source = os.path.join(BUILD, "hift_source.bin")
    flow_noise = os.path.join(BUILD, "flow_noise.bin")
    tokenizer_dir = os.path.join(BUILD, "tokenizer")
    prompt_dir = os.path.join(BUILD, "prompt")

    tmp = tempfile.mkdtemp(prefix="velum_segments_")
    segments_json = os.path.join(tmp, "segments.json")
    seg_dir = os.path.join(tmp, "segments")
    out_wav = os.path.join(tmp, "combined.wav")

    with open(segments_json, "w", encoding="utf-8") as f:
        json.dump(SEGMENTS, f, ensure_ascii=False)

    cmd = [BIN,
           "--segments-file", segments_json,
           "--segments-dir", seg_dir,
           "--out", out_wav,
           "--segment-gap-ms", str(GAP_MS),
           "--instruct", DEFAULT_INSTRUCT,
           "--seed", "0",
           "--llm", llm, "--flow", flow, "--hift", hift,
           "--hift-source", hift_source,
           "--flow-noise", flow_noise,
           "--tokenizer-dir", tokenizer_dir,
           "--prompt-dir", prompt_dir]
    print("running:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stderr, flush=True)
        sys.exit(f"velum returned {proc.returncode} for the segment synthesis")
    print(proc.stderr, flush=True)
    has_cuda = "CUDA" in proc.stderr  # from the "velum: ggml backend = CUDA0" line

    # 1. concatenated output exists and is non-empty.
    assert os.path.exists(out_wav), f"missing output {out_wav}"
    combined = wav_frames(out_wav)
    assert combined > 0, "combined wav is empty"

    # 2. each per-segment wav exists.
    per_seg = []
    for i in range(1, len(SEGMENTS) + 1):
        p = os.path.join(seg_dir, f"segment_{i:03d}.wav")
        assert os.path.exists(p), f"missing per-segment wav {p}"
        per_seg.append(wav_frames(p))

    # 3. concatenated duration == sum(per-segment) + sum(per-segment gaps),
    #    where the last segment's gap_after_ms is ignored.
    gaps = [gap_samples(i) for i in range(len(SEGMENTS))]
    expected = sum(per_seg) + sum(gaps)
    print(f"segments={per_seg} gaps={gaps} sum={sum(per_seg)} "
          f"expected={expected} combined={combined}", flush=True)
    assert combined >= expected, f"combined {combined} < sum+gaps {expected}"
    assert combined == expected, (
        f"combined {combined} != exact sum+gaps {expected} "
        f"(unexpected overlap/crossfade or wrong per-segment gap)")

    # 4. the instruction wrapper rejects a caller-supplied prefix / <|endofprompt|>.
    base = ["--prompt-dir", prompt_dir, "--out", os.path.join(tmp, "err.wav")]
    run_expect_fail(
        ["--text", "你好。",
         "--instruct", "You are a helpful assistant. 请用普通话表达。"] + base,
        'already contains the "You are a helpful assistant" prefix')
    run_expect_fail(
        ["--text", "你好。",
         "--instruct", "请用普通话表达。<|endofprompt|>"] + base,
        "already contains <|endofprompt|>")

    # 5. out-of-memory: a very long input must exit with code 3 and a clear
    #    "velum: out of memory: ..." diagnostic (not a ggml abort). Only
    #    meaningful on CUDA (the Flow DiT pre-check and LLM graph are gated on
    #    device VRAM); on CPU the same input may simply succeed (or OOM host RAM
    #    without the fixed VRAM limit), so skip it there.
    if has_cuda:
        long_text = os.path.join(tmp, "long.txt")
        with open(long_text, "w", encoding="utf-8") as f:
            f.write(LONG_TEXT)
        proc = subprocess.run(
            [BIN, "--text-file", long_text, "--out", os.path.join(tmp, "long.wav"),
             "--seed", "0", "--llm", llm, "--flow", flow, "--hift", hift,
             "--hift-source", hift_source, "--flow-noise", flow_noise,
             "--tokenizer-dir", tokenizer_dir, "--prompt-dir", prompt_dir],
            capture_output=True, text=True, timeout=300)
        assert proc.returncode == 3, (
            f"expected exit code 3 (out of memory) for a very long input, "
            f"got {proc.returncode}\nstderr:\n{proc.stderr}")
        assert "out of memory" in proc.stderr, (
            f"expected an 'out of memory' diagnostic, got stderr:\n{proc.stderr}")
        print("ok: very long input exits 3 with an out-of-memory diagnostic",
              flush=True)
    else:
        print("skip: out-of-memory test requires a CUDA backend", flush=True)

    print("PASS: 3-segment multi-instruct synthesis concatenates to "
          "sum(segments) + per-segment gaps with per-segment wavs written, the "
          "instruction wrapper rejects a caller-supplied prefix/<|endofprompt|>, "
          "and (on CUDA) a very long input exits 3 instead of crashing.")


if __name__ == "__main__":
    main()
