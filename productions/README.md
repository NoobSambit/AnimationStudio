# Productions

Each reel or short lives in its own subdirectory (`productions/<slug>/`):

```text
productions/<slug>/
├── script.md          # Hook, beats, target duration, language register (Hindi / West Bengali)
├── audio/             # Generated voiceover WAVs, music stems, SFX
├── subtitles/         # Faster Whisper SRT + word-timestamped JSON
├── blender/           # .blend source files and preview/final frame sequences
├── composition/       # HyperFrames (index.html, compositions/) or Remotion project
└── renders/           # Preview and delivery MP4s (1080x1920, 30 fps)
```
