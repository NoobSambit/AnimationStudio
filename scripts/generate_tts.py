#!/usr/bin/env python3
"""Generate Indic voiceovers offline using ai4bharat/indic-parler-tts."""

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
    invoke torchaudio at inference time, only audiotools imports it at module load.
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Indic Parler-TTS generator")
    parser.add_argument("--jobs", required=True, help="Path to JSON list of {id, language, speaker, text, description, out}")
    parser.add_argument("--threads", type=int, default=16, help="PyTorch CPU intra-op threads")
    parser.add_argument("--report", help="Optional JSON benchmark report output path")
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    install_torchaudio_shim()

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

    results = []
    for job in jobs:
        text = unicodedata.normalize("NFC", job["text"].strip())
        description = job["description"].strip()
        out_path = Path(job["out"])
        out_path.parent.mkdir(parents=True, exist_ok=True)

        desc_inputs = desc_tokenizer(description, return_tensors="pt")
        prompt_inputs = prompt_tokenizer(text, return_tensors="pt")

        g0 = time.perf_counter()
        with torch.inference_mode():
            generation = model.generate(
                input_ids=desc_inputs.input_ids,
                attention_mask=desc_inputs.attention_mask,
                prompt_input_ids=prompt_inputs.input_ids,
                prompt_attention_mask=prompt_inputs.attention_mask,
            )
        gen_sec = time.perf_counter() - g0

        audio_arr = generation.cpu().numpy().squeeze()
        sr = int(model.config.sampling_rate)
        sf.write(str(out_path), audio_arr, sr)

        duration_sec = float(len(audio_arr) / sr)
        rtf = gen_sec / duration_sec if duration_sec > 0 else 0.0
        entry = {
            "id": job["id"],
            "language": job.get("language"),
            "speaker": job.get("speaker"),
            "text": text,
            "prompt_tokens": int(prompt_inputs.input_ids.shape[-1]),
            "out": str(out_path),
            "sample_rate": sr,
            "audio_duration_sec": round(duration_sec, 3),
            "generation_sec": round(gen_sec, 3),
            "real_time_factor": round(rtf, 3),
        }
        results.append(entry)
        print(json.dumps(entry, ensure_ascii=False))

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
    print("SUMMARY:", json.dumps({"model_load_sec": summary["model_load_sec"], "peak_rss_mb": peak_rss_mb}))


if __name__ == "__main__":
    main()
