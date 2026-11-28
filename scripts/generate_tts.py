#!/usr/bin/env python3
"""Generate Indic voiceovers offline using ai4bharat/indic-parler-tts.

Supports:
- Per-job sampling controls: do_sample, temperature, top_p, top_k,
  repetition_penalty, min_new_tokens, max_new_tokens, seed.
- Single-pass continuous generation OR beat-by-beat phrase generation
  (`segments`: [{id, text, description, generation_params?, pause_after_ms?}])
  stitched with short edge fades and configurable natural pauses.
"""

from __future__ import annotations

import argparse
import glob
import importlib.machinery
import json
import os
import resource
import sys
import time
import types
import unicodedata
from pathlib import Path


def install_torchaudio_shim() -> None:
    """Stub torchaudio before importing parler_tts.

    The indic-audio venv pairs torch 2.15.0+cpu with torchaudio 2.11.1 (CUDA),
    which fails to import due to missing libc10_cuda.so. parler_tts/dac do not
    invoke torchaudio at inference time; only audiotools imports it on load.
    """
    if "torchaudio" in sys.modules:
        return
    ta = types.ModuleType("torchaudio")
    ta.__version__ = "2.0.0"
    ta.__spec__ = importlib.machinery.ModuleSpec("torchaudio", None)
    ta.functional = types.ModuleType("torchaudio.functional")
    ta.sox_effects = types.ModuleType("torchaudio.sox_effects")
    sys.modules["torchaudio"] = ta
    sys.modules["torchaudio.functional"] = ta.functional
    sys.modules["torchaudio.sox_effects"] = ta.sox_effects


def resolve_local_snapshot(repo_id: str) -> str:
    slug = "models--" + repo_id.replace("/", "--")
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / slug / "snapshots"
    snaps = sorted(glob.glob(str(hub_dir / "*")))
    if not snaps:
        raise FileNotFoundError(f"No cached Hugging Face snapshot found for {repo_id} in {hub_dir}")
    return snaps[-1]


def synthesize_one(
    *,
    model,
    prompt_tokenizer,
    desc_tokenizer,
    torch_mod,
    text: str,
    description: str,
    gen_params: dict,
):
    text_nfc = unicodedata.normalize("NFC", text.strip())
    desc_clean = description.strip()

    seed = gen_params.get("seed")
    desc_inputs = desc_tokenizer(desc_clean, return_tensors="pt")
    prompt_inputs = prompt_tokenizer(text_nfc, return_tensors="pt")
    sr = int(model.config.sampling_rate)

    total_gen_sec = 0.0
    max_attempts = 3
    for attempt in range(max_attempts):
        cur_params = dict(gen_params)
        if attempt > 0:
            if seed is not None:
                cur_params["seed"] = int(seed) + attempt
            cur_params["repetition_penalty"] = 1.0
            cur_params["temperature"] = max(0.9, float(cur_params.get("temperature", 1.0)))

        cur_seed = cur_params.get("seed")
        if cur_seed is not None:
            torch_mod.manual_seed(int(cur_seed))

        kwargs = {
            "input_ids": desc_inputs.input_ids,
            "attention_mask": desc_inputs.attention_mask,
            "prompt_input_ids": prompt_inputs.input_ids,
            "prompt_attention_mask": prompt_inputs.attention_mask,
            "do_sample": bool(cur_params.get("do_sample", True)),
        }
        for key in ("temperature", "top_p", "top_k", "repetition_penalty", "min_new_tokens", "max_new_tokens"):
            if key in cur_params and cur_params[key] is not None:
                kwargs[key] = cur_params[key]

        t0 = time.perf_counter()
        with torch_mod.inference_mode():
            generation = model.generate(**kwargs)
        total_gen_sec += time.perf_counter() - t0
        audio_arr = generation.cpu().numpy().squeeze().astype("float32")

        rms = float((audio_arr ** 2).mean() ** 0.5) if len(audio_arr) else 0.0
        dur = len(audio_arr) / sr
        max_tok = cur_params.get("max_new_tokens")
        hit_cap = max_tok is not None and dur >= (int(max_tok) / 86.13) * 0.96
        if rms >= 0.004 and not hit_cap:
            break
        print(
            f"[WARN] synthesis retry {attempt + 1}/{max_attempts} (rms={rms:.5f}, dur={dur:.2f}s)",
            file=sys.stderr,
            flush=True,
        )

    return audio_arr, int(prompt_inputs.input_ids.shape[-1]), total_gen_sec, text_nfc


def trim_edge_silence(np_mod, audio, sr: int, threshold: float = 0.008, pad_ms: int = 35):
    """Trim dead digital silence at start/end while keeping a natural pad."""
    abs_a = np_mod.abs(audio)
    idx = np_mod.where(abs_a > threshold)[0]
    if len(idx) == 0:
        return audio
    pad = int(sr * pad_ms / 1000)
    start = max(0, int(idx[0]) - pad)
    end = min(len(audio), int(idx[-1]) + pad)
    return audio[start:end]


def apply_micro_fades(np_mod, audio, sr: int, fade_ms: int = 12):
    n = min(int(sr * fade_ms / 1000), len(audio) // 4)
    if n <= 1:
        return audio
    out = audio.copy()
    ramp = np_mod.linspace(0.0, 1.0, n, dtype=out.dtype)
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Indic Parler-TTS generator")
    parser.add_argument("--jobs", required=True, help="Path to JSON list of synthesis jobs")
    parser.add_argument("--threads", type=int, default=16, help="PyTorch CPU intra-op threads")
    parser.add_argument("--report", help="Optional JSON benchmark report output path")
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    install_torchaudio_shim()

    import numpy as np
    import soundfile as sf
    import torch
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import PreTrainedTokenizerFast, T5TokenizerFast

    torch.set_num_threads(args.threads)
    jobs = json.loads(Path(args.jobs).read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    indic_snap = resolve_local_snapshot("ai4bharat/indic-parler-tts")
    flan_snap = resolve_local_snapshot("google/flan-t5-large")

    model = ParlerTTSForConditionalGeneration.from_pretrained(indic_snap, local_files_only=True).to("cpu")
    model.eval()
    prompt_tokenizer = PreTrainedTokenizerFast.from_pretrained(indic_snap, local_files_only=True)
    desc_tokenizer = T5TokenizerFast.from_pretrained(flan_snap, local_files_only=True)
    load_sec = time.perf_counter() - t0

    sr = int(model.config.sampling_rate)
    results = []

    for job in jobs:
        out_path = Path(job["out"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        base_params = dict(job.get("generation_params") or {})

        if "segments" in job and job["segments"]:
            pieces = []
            seg_logs = []
            total_gen_sec = 0.0
            total_tokens = 0
            combined_text_parts = []
            for idx, seg in enumerate(job["segments"]):
                seg_params = {**base_params, **(seg.get("generation_params") or {})}
                arr, n_tok, g_sec, txt_nfc = synthesize_one(
                    model=model,
                    prompt_tokenizer=prompt_tokenizer,
                    desc_tokenizer=desc_tokenizer,
                    torch_mod=torch,
                    text=seg["text"],
                    description=seg["description"],
                    gen_params=seg_params,
                )
                arr = trim_edge_silence(np, arr, sr, threshold=0.008, pad_ms=35)
                arr = apply_micro_fades(np, arr, sr, fade_ms=12)
                if seg.get("out"):
                    seg_p = Path(seg["out"])
                    seg_p.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(str(seg_p), arr, sr)

                pieces.append(arr)
                pause_ms = int(seg.get("pause_after_ms", 250))
                if idx < len(job["segments"]) - 1 and pause_ms > 0:
                    pieces.append(np.zeros(int(sr * pause_ms / 1000), dtype=np.float32))

                total_gen_sec += g_sec
                total_tokens += n_tok
                combined_text_parts.append(txt_nfc)
                seg_logs.append({
                    "id": seg["id"],
                    "text": txt_nfc,
                    "description": seg["description"],
                    "generation_params": seg_params,
                    "prompt_tokens": n_tok,
                    "audio_duration_sec": round(len(arr) / sr, 3),
                    "generation_sec": round(g_sec, 3),
                    "pause_after_ms": pause_ms if idx < len(job["segments"]) - 1 else 0,
                })

            audio_arr = np.concatenate(pieces) if pieces else np.zeros(1, dtype=np.float32)
            sf.write(str(out_path), audio_arr, sr)
            duration_sec = float(len(audio_arr) / sr)
            rtf = total_gen_sec / duration_sec if duration_sec > 0 else 0.0
            entry = {
                "id": job["id"],
                "mode": "beat_directed",
                "language": job.get("language"),
                "speaker": job.get("speaker"),
                "style": job.get("style"),
                "text": " ".join(combined_text_parts),
                "prompt_tokens": total_tokens,
                "out": str(out_path),
                "sample_rate": sr,
                "audio_duration_sec": round(duration_sec, 3),
                "generation_sec": round(total_gen_sec, 3),
                "real_time_factor": round(rtf, 3),
                "segments": seg_logs,
            }
        else:
            audio_arr, n_tok, gen_sec, txt_nfc = synthesize_one(
                model=model,
                prompt_tokenizer=prompt_tokenizer,
                desc_tokenizer=desc_tokenizer,
                torch_mod=torch,
                text=job["text"],
                description=job["description"],
                gen_params=base_params,
            )
            sf.write(str(out_path), audio_arr, sr)
            duration_sec = float(len(audio_arr) / sr)
            rtf = gen_sec / duration_sec if duration_sec > 0 else 0.0
            entry = {
                "id": job["id"],
                "mode": job.get("mode", "continuous"),
                "language": job.get("language"),
                "speaker": job.get("speaker"),
                "style": job.get("style"),
                "text": txt_nfc,
                "description": job["description"],
                "generation_params": base_params,
                "prompt_tokens": n_tok,
                "out": str(out_path),
                "sample_rate": sr,
                "audio_duration_sec": round(duration_sec, 3),
                "generation_sec": round(gen_sec, 3),
                "real_time_factor": round(rtf, 3),
            }

        results.append(entry)
        print(json.dumps({k: v for k, v in entry.items() if k != "segments"}, ensure_ascii=False), flush=True)

    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    summary = {
        "model": "ai4bharat/indic-parler-tts",
        "device": "cpu",
        "torch_version": torch.__version__,
        "num_threads": torch.get_num_threads(),
        "model_load_sec": round(load_sec, 3),
        "peak_rss_mb": peak_rss_mb,
        "jobs": results,
    }
    if args.report:
        Path(args.report).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SUMMARY:", json.dumps({"model_load_sec": summary["model_load_sec"], "peak_rss_mb": peak_rss_mb}), flush=True)


if __name__ == "__main__":
    main()
