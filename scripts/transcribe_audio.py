#!/usr/bin/env python3
"""Transcribe audio with local Faster Whisper and emit SRT + word-timestamped JSON.

Supports optional `initial_prompt` (strongly recommended for Bengali to prevent
Whisper from drifting into Devanagari/Romanized script) and optional
`reference_text` to produce aligned canonical-script subtitles alongside raw ASR.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
import unicodedata
from pathlib import Path


def resolve_whisper_snapshot(model_name: str) -> str:
    slug = "models--Systran--faster-whisper-" + model_name
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / slug / "snapshots"
    snaps = sorted(glob.glob(str(hub_dir / "*")))
    if not snaps:
        raise FileNotFoundError(f"No cached snapshot for {slug} in {hub_dir}")
    return snaps[-1]


def fmt_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def align_reference_words(reference_text: str, asr_words: list[dict], audio_duration: float) -> list[dict]:
    """Map canonical NFC script words onto ASR word timestamps proportionally."""
    ref_tokens = [unicodedata.normalize("NFC", t) for t in reference_text.strip().split() if t.strip()]
    if not ref_tokens:
        return []
    if not asr_words:
        step = audio_duration / len(ref_tokens)
        return [
            {"id": f"c{i}", "text": tok, "start": round(i * step, 3), "end": round((i + 1) * step, 3)}
            for i, tok in enumerate(ref_tokens)
        ]

    speech_start = asr_words[0]["start"]
    speech_end = asr_words[-1]["end"]
    if len(ref_tokens) == len(asr_words):
        return [
            {"id": f"c{i}", "text": tok, "start": asr_words[i]["start"], "end": asr_words[i]["end"]}
            for i, tok in enumerate(ref_tokens)
        ]

    # Distribute proportional to character weight across [speech_start, speech_end]
    weights = [max(1, len(tok)) for tok in ref_tokens]
    total_w = sum(weights)
    span = max(0.1, speech_end - speech_start)
    cursor = speech_start
    aligned = []
    for i, (tok, w) in enumerate(zip(ref_tokens, weights)):
        dur = span * (w / total_w)
        aligned.append({
            "id": f"c{i}",
            "text": tok,
            "start": round(cursor, 3),
            "end": round(cursor + dur, 3),
        })
        cursor += dur
    return aligned


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Faster Whisper subtitle generator")
    parser.add_argument("--manifest", required=True, help="JSON list of {id, audio, language, out_dir, initial_prompt?, reference_text?}")
    parser.add_argument("--model", default="medium", help="Cached Systran faster-whisper variant (default: medium)")
    parser.add_argument("--threads", type=int, default=8, help="CTranslate2 CPU threads")
    parser.add_argument("--beam-size", type=int, default=2, help="Beam size (default: 2 to avoid Bengali loop stalls)")
    parser.add_argument("--report", help="Optional JSON benchmark report output path")
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    from faster_whisper import WhisperModel

    t0 = time.perf_counter()
    snap = resolve_whisper_snapshot(args.model)
    model = WhisperModel(snap, device="cpu", compute_type="int8", cpu_threads=args.threads, local_files_only=True)
    load_sec = time.perf_counter() - t0

    jobs = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    results = []

    for job in jobs:
        audio_path = Path(job["audio"])
        out_dir = Path(job["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        lang = job["language"]
        initial_prompt = job.get("initial_prompt")
        if initial_prompt:
            initial_prompt = unicodedata.normalize("NFC", initial_prompt)

        s0 = time.perf_counter()
        segments_iter, info = model.transcribe(
            str(audio_path),
            language=lang,
            initial_prompt=initial_prompt,
            word_timestamps=True,
            vad_filter=True,
            beam_size=args.beam_size,
            condition_on_previous_text=False,
            repetition_penalty=1.1,
            no_repeat_ngram_size=3,
        )
        segments = []
        words_flat = []
        srt_lines = []
        idx = 1

        for seg in segments_iter:
            seg_text = unicodedata.normalize("NFC", seg.text.strip())
            seg_words = []
            for w in seg.words or []:
                w_entry = {
                    "id": f"w{len(words_flat)}",
                    "text": unicodedata.normalize("NFC", w.word.strip()),
                    "start": round(float(w.start), 3),
                    "end": round(float(w.end), 3),
                    "probability": round(float(w.probability), 3),
                }
                seg_words.append(w_entry)
                words_flat.append(w_entry)

            segments.append({
                "id": idx,
                "start": round(float(seg.start), 3),
                "end": round(float(seg.end), 3),
                "text": seg_text,
                "words": seg_words,
            })
            srt_lines.append(f"{idx}\n{fmt_srt_time(seg.start)} --> {fmt_srt_time(seg.end)}\n{seg_text}\n")
            idx += 1

        infer_sec = time.perf_counter() - s0

        stem = audio_path.stem
        srt_path = out_dir / f"{stem}.srt"
        json_path = out_dir / f"{stem}.transcript.json"

        srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

        canonical_words = []
        if job.get("reference_text"):
            canonical_words = align_reference_words(job["reference_text"], words_flat, float(info.duration))

        payload = {
            "id": job["id"],
            "audio": str(audio_path),
            "model": f"Systran/faster-whisper-{args.model}",
            "language": lang,
            "initial_prompt_used": bool(initial_prompt),
            "detected_language": info.language,
            "language_probability": round(float(info.language_probability), 4),
            "audio_duration_sec": round(float(info.duration), 3),
            "transcribe_sec": round(infer_sec, 3),
            "segments": segments,
            "words": words_flat,
            "canonical_words": canonical_words,
        }
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        summary_row = {
            "id": job["id"],
            "audio_duration_sec": payload["audio_duration_sec"],
            "transcribe_sec": payload["transcribe_sec"],
            "word_count": len(words_flat),
            "srt": str(srt_path),
            "json": str(json_path),
            "text": " ".join(s["text"] for s in segments),
        }
        results.append(summary_row)
        print(json.dumps(summary_row, ensure_ascii=False))

    if args.report:
        Path(args.report).write_text(
            json.dumps(
                {
                    "model": f"Systran/faster-whisper-{args.model}",
                    "compute_type": "int8",
                    "cpu_threads": args.threads,
                    "model_load_sec": round(load_sec, 3),
                    "jobs": results,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
