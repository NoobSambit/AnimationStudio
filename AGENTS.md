# AnimationStudio — Workspace Instructions

Autonomous animation studio producing vertical (9:16, 1080×1920, 30 fps) YouTube Shorts and Instagram Reels for Hindi and Bengali audiences.

## Directory Layout

- `productions/<slug>/`: Per-reel workspace (`audio/`, `subtitles/`, `composition/`, `blender/`, `renders/`).
- `assets/fonts/`: Local Noto Sans/Serif Devanagari & Bengali `.ttf` files for `@font-face` embedding.
- `assets/audio/auditions/`: Voice auditions, transcripts, and benchmark logs.
- `assets/audio/{music,sfx}/`: Reusable background music and SFX.
- `assets/3d/`: Reusable `.blend` scenes, rigs, props, and HDRIs.
- `assets/typography-check/`: Unicode shaping test page and Chromium render verification.
- `scripts/`: Thin CLI wrappers for local TTS, Faster Whisper subtitles, and typography checks.

## Available Skills & Tools (Reuse First)

Read the relevant global skill (`~/.gemini/config/skills/<skill>/SKILL.md`) before building:
- **2D Motion / Video Composition**: `hyperframes`, `hyperframes-cli`, `hyperframes-registry`, `media-use`, `gsap-core`, `gsap-timeline`, `gsap-plugins`, `remotion-best-practices`.
  - Use cached HyperFrames binary when offline: `~/.npm/_npx/702923228c2ce1e6/node_modules/.bin/hyperframes` with `HYPERFRAMES_BROWSER_PATH=/home/noobsambit/.cache/ms-playwright/chromium_headless_shell-1234/chrome-headless-shell-linux64/chrome-headless-shell`.
- **3D & Lookdev**: `blender-core`, `blender-rendering`, `blender-lighting-lookdev`, `blender-animation`, `blender-asset-qa`.
  - **Blender 5.3.0** (`OPTIX` on RTX 4050 verified). Live MCP (`localhost:9876`) requires Blender GUI open with the MCP addon server connected; otherwise run headless via `blender-core/scripts/run_in_blender.py` (outside sandbox so `/opt/cuda`, `/opt/rocm`, `/opt/intel` dynamic libs resolve).
- **Local Audio & Subtitles (`~/.local/share/indic-audio`)**:
  - **TTS**: `ai4bharat/indic-parler-tts` (CPU, PyTorch `2.15.0+cpu`, 44.1 kHz WAV). Use `scripts/generate_tts.py` (includes `torchaudio` stub, `PreTrainedTokenizerFast` workaround, and silence/EOS retry guard—do not modify the venv). Keep `repetition_penalty=1.0` (values `>1.0` can suppress codebook EOS), pass explicit `seed`, and use `scripts/postprocess_audio.py` (`highpass=80`, gentle EQ/de-ess, 2.2:1 compression, `-16 LUFS` loudnorm) since raw TTS levels vary from `-18` to `-40 LUFS`.
  - **ASR / Subtitles**: `faster-whisper` (`Systran/faster-whisper-medium`, CPU `int8`). Use `scripts/transcribe_audio.py`.

## Hardware & Rendering Constraints

- **GPU**: NVIDIA RTX 4050 Laptop (6 GB VRAM, 140W max TGP). Keep Cycles scenes compact, enable adaptive sampling + OptiX denoising, use texture limits / Simplify for lookdev, and avoid VRAM spikes (>5 GB).
- **RAM**: 16 GB system RAM (shared with Chromium, Node, Blender, and CPU PyTorch). Never run heavy Blender renders and Indic Parler-TTS concurrently.
- **Preview First**: Always verify layout/timing at low-res or frame snapshots (`hyperframes check --json`, `hyperframes snapshot`, Blender `preview` preset / `review_shots.py`) before final 1080×1920 rendering.
- **Zero Extra Spend / Offline Discipline**: No paid APIs, no large model downloads, no package reinstalls or driver changes. Preserve editable source files (`.html`, `.tsx`, `.blend`).

## Language, Narration & Typography Standards

- **Narration-First Timing**: Generate and audit TTS audio + word timestamps before locking scene timings.
- **Native Register**:
  - **Hindi**: Natural, conversational spoken Hindi (everyday idiom; avoid stiff Sanskritized machine-translation phrasing). Recommended voices: `Rohit` (M), `Divya` (F).
  - **Bengali**: Natural West Bengali *Cholitobhasha* (Kolkata conversational cadence; avoid *Sadhubhasha* or unnatural Dhaka/machine phrasing unless requested). Recommended voices: `Arjun` (M), `Aditi` (F).
- **Unicode & Fonts**:
  - Always normalize text to **NFC** before rendering or TTS.
  - Embed `Noto Sans Devanagari` / `Noto Serif Devanagari` and `Noto Sans Bengali` / `Noto Serif Bengali` via `@font-face` from `assets/fonts/` (never rely on generic sans fallbacks).
  - Verify conjuncts, *matras*, *chandrabindu* (`ঁ` / `ँ`), *hasanta/virama* (`্` / `्`), and *reph* render properly in Chromium (`scripts/verify_typography.mjs`). Never apply `letter-spacing` on Indic scripts (breaks conjunct shaping).
- **9:16 Safe Zones**: Keep key visuals and burned-in captions inside HyperFrames' 9:16 safe area (x: 120–888 px, y: 288–1248 px on 1080×1920) and `font-size >= 28px`.
