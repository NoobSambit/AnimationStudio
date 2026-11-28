# Expressivity Voice Auditions & Multi-Beat Narration Lab

Controlled experiments using `ai4bharat/indic-parler-tts` (CPU, `torch 2.15.0+cpu`, 44.1 kHz) and FFmpeg studio broadcast post-processing (`-16 LUFS`, `-1.5 dBTP`).

## Directory Structure

- `hi/{rohit,divya}/*.wav`: Raw 6-style controlled Hindi auditions (`01_neutral_baseline` through `06_expressive_storytelling`).
- `bn/{arjun,aditi}/*.wav`: Raw 6-style controlled Bengali auditions (`01_neutral_baseline` through `06_expressive_storytelling`).
- `narrations/`: Continuous vs. 5-beat phrase-directed narrations (`hi_rohit_*`, `bn_arjun_*`, plus per-beat stems under `*_beats/`).
- `processed/`: Loudness-normalized (`-16 LUFS`) and studio-conditioned (`highpass=80`, gentle clarity EQ + de-ess, 2.2:1 `acompressor`, edge-silence trimmed) counterparts for every track.
- `ab_comparisons/`: Normalized A/B comparison WAVs separated by 650 ms silence + soft 587 Hz chime markers:
  - `ab_hi_rohit_6styles.wav`
  - `ab_hi_divya_6styles.wav`
  - `ab_bn_arjun_6styles.wav`
  - `ab_bn_aditi_6styles.wav`
  - `ab_hi_continuous_vs_beat_directed.wav`
  - `ab_bn_continuous_vs_beat_directed.wav`
  - `ab_raw_norm_vs_postprocessed_hi_rohit.wav`
  - `ab_raw_norm_vs_postprocessed_bn_arjun.wav`

## Reproducible Specs & Telemetry

- `auditions_hi_12.json` / `report_hi_12.json`
- `auditions_bn_12.json` / `report_bn_12.json`
- `narrations_4.json` / `report_narrations_4.json`
- `postprocess_manifest.json` / `acoustic_metrics.json`

## Key Findings

1. **Always use `repetition_penalty=1.0`** with `indic-parler-tts` multi-codebook generation; `1.05` caused silent/EOS-miss collapse on `Divya`.
2. **Loudness normalization is mandatory**: raw Indic Parler-TTS output varied by **22.6 LUFS** across speakers (`Rohit -18.2 LUFS` vs. `Aditi -40.8 LUFS`).
3. **Human listening verification required**: objective F0 median/IQR shifts confirm acoustic responsiveness to style prompts, but perceptual naturalness must be verified by human listening.
