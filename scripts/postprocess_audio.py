#!/usr/bin/env python3
"""Studio broadcast audio post-processing, acoustic telemetry, and A/B builder.

Applies transparent creator-voice conditioning via FFmpeg:
1. Gentle edge silence trimming (preserves breath onset) + 15 ms micro-fades
2. 80 Hz high-pass filter (removes low-end rumble)
3. Subtle vocal clarity EQ + narrow 6.8 kHz sibilance taming (-2 dB, no muffling)
4. Gentle compression (ratio 2.2:1, threshold -18 dB, soft knee)
5. Two-pass EBU R128 loudness normalization (-16 LUFS, -1.5 dBTP, LRA 9)

Never applies pitch shifting or artificial timbre distortion.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


BROADCAST_CHAIN = (
    "silenceremove=start_periods=1:start_duration=0.05:start_threshold=-42dB,"
    "areverse,"
    "silenceremove=start_periods=1:start_duration=0.05:start_threshold=-42dB,"
    "areverse,"
    "highpass=f=80,"
    "equalizer=f=220:t=q:w=1.2:g=1.2,"
    "equalizer=f=3200:t=q:w=1.5:g=1.5,"
    "equalizer=f=6800:t=q:w=2.2:g=-2.0,"
    "acompressor=threshold=-18dB:ratio=2.2:attack=12:release=140:makeup=1.5:knee=4"
)


def measure_ebur128(wav_path: Path) -> dict:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(wav_path), "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    txt = proc.stderr
    summary_idx = txt.rfind("Summary:")
    tail = txt[summary_idx:] if summary_idx != -1 else txt
    i_match = re.search(r"I:\s*([-\d.]+)\s*LUFS", tail)
    lra_match = re.search(r"LRA:\s*([-\d.]+)\s*LU", tail)
    tp_match = re.search(r"Peak:\s*([-\d.]+)\s*dBFS", tail)
    return {
        "integrated_lufs": float(i_match.group(1)) if i_match else None,
        "lra_lu": float(lra_match.group(1)) if lra_match else None,
        "true_peak_dbfs": float(tp_match.group(1)) if tp_match else None,
    }


def measure_acoustics(wav_path: Path) -> dict:
    y, sr = sf.read(str(wav_path))
    if y.ndim > 1:
        y = y.mean(axis=1)
    rms = librosa.feature.rms(y=y)[0]
    f0, _, _ = librosa.pyin(y.astype(np.float32), fmin=65, fmax=420, sr=sr)
    vf0 = f0[~np.isnan(f0)] if f0 is not None else np.array([])
    ebur = measure_ebur128(wav_path)
    return {
        "duration_sec": round(len(y) / sr, 3),
        "sample_rate": sr,
        "rms_mean": round(float(rms.mean()), 5),
        "rms_cv": round(float(rms.std() / (rms.mean() + 1e-9)), 3),
        "f0_median_hz": round(float(np.median(vf0)), 1) if len(vf0) else None,
        "f0_iqr_hz": round(float(np.percentile(vf0, 75) - np.percentile(vf0, 25)), 1) if len(vf0) else None,
        "f0_std_hz": round(float(vf0.std()), 1) if len(vf0) else None,
        **ebur,
    }


def two_pass_loudnorm(in_wav: Path, out_wav: Path, apply_chain: bool = True, target_i: float = -16.0) -> None:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    prefix = f"{BROADCAST_CHAIN}," if apply_chain else ""
    pass1_filter = f"{prefix}loudnorm=I={target_i}:TP=-1.5:LRA=9:print_format=json"
    p1 = subprocess.run(
        ["ffmpeg", "-hide_banner", "-y", "-i", str(in_wav), "-af", pass1_filter, "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", p1.stderr, re.DOTALL)
    if not m:
        raise RuntimeError(f"Could not parse loudnorm JSON for {in_wav}:\n{p1.stderr[-500:]}")
    stats = json.loads(m.group(0))

    pass2_filter = (
        f"{prefix}loudnorm=I={target_i}:TP=-1.5:LRA=9:"
        f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:linear=true"
    )
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-y", "-i", str(in_wav), "-af", pass2_filter, "-ar", "44100", "-c:a", "pcm_s16le", str(out_wav)],
        capture_output=True,
        text=True,
        check=True,
    )


def make_chime(sr: int = 44100, freq: float = 660.0, ms: int = 90, amp: float = 0.08) -> np.ndarray:
    t = np.linspace(0.0, ms / 1000.0, int(sr * ms / 1000.0), endpoint=False, dtype=np.float32)
    env = np.hanning(len(t)).astype(np.float32)
    return (amp * np.sin(2.0 * np.pi * freq * t) * env).astype(np.float32)


def build_ab_comparison(tracks: list[Path], out_wav: Path, gap_ms: int = 650) -> None:
    """Concatenate normalized tracks with soft chime + silence separators."""
    sr = 44100
    gap_half = np.zeros(int(sr * (gap_ms / 2) / 1000), dtype=np.float32)
    chime = make_chime(sr=sr, freq=587.33, ms=85, amp=0.07)
    parts = []
    for idx, p in enumerate(tracks):
        y, file_sr = sf.read(str(p))
        if y.ndim > 1:
            y = y.mean(axis=1)
        if file_sr != sr:
            y = librosa.resample(y.astype(np.float32), orig_sr=file_sr, target_sr=sr)
        if idx > 0:
            parts.extend([gap_half, chime, gap_half])
        parts.append(y.astype(np.float32))
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), np.concatenate(parts), sr, subtype="PCM_16")


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-process and analyze TTS auditions")
    parser.add_argument("--manifest", required=True, help="JSON {files: [{id, raw, processed?, norm_only?}], ab_groups: [{out, inputs: [...]}]}")
    parser.add_argument("--report", required=True, help="Output JSON metrics report")
    args = parser.parse_args()

    cfg = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    file_metrics = []

    for item in cfg.get("files", []):
        raw_p = Path(item["raw"])
        row = {"id": item["id"], "raw_path": str(raw_p), "raw_metrics": measure_acoustics(raw_p)}
        if item.get("norm_only"):
            norm_p = Path(item["norm_only"])
            two_pass_loudnorm(raw_p, norm_p, apply_chain=False)
            row["norm_only_path"] = str(norm_p)
            row["norm_only_metrics"] = measure_acoustics(norm_p)
        if item.get("processed"):
            proc_p = Path(item["processed"])
            two_pass_loudnorm(raw_p, proc_p, apply_chain=True)
            row["processed_path"] = str(proc_p)
            row["processed_metrics"] = measure_acoustics(proc_p)
        file_metrics.append(row)
        print(json.dumps({"id": item["id"], "raw_f0_iqr": row["raw_metrics"]["f0_iqr_hz"], "raw_lufs": row["raw_metrics"]["integrated_lufs"]}, ensure_ascii=False), flush=True)

    ab_outputs = []
    for ab in cfg.get("ab_groups", []):
        out_p = Path(ab["out"])
        build_ab_comparison([Path(x) for x in ab["inputs"]], out_p)
        ab_outputs.append({"id": ab["id"], "out": str(out_p), "metrics": measure_acoustics(out_p)})

    Path(args.report).write_text(
        json.dumps({"files": file_metrics, "ab_comparisons": ab_outputs}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
