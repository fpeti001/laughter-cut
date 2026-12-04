# Laughter Cut

Standalone FastAPI web app: upload a video, detect laughter, identify the likely cause via the DeepSeek API, and export a highlights cut. FFmpeg handles audio extraction and video export.

## Pipeline

1. **Transcribe locally** with Faster Whisper `large-v3-turbo` (default Hungarian, optional auto-detect, word-level timestamps). Generates browser subtitles + downloadable SRT.
2. **Detect laughter locally** with the official Zencastr `zencastr/laughter-detection` ONNX graph (`high_recall` operating point; spectral fallback only if the model file is missing).
3. **Analyze cause** with the DeepSeek API: per laughter group it sends laugh timestamps, transcript excerpts, and video frames, and gets back trigger, evidence, clip start/end, and an include/skip/uncertain decision. Frames + API analysis can be retried without repeating transcription (`POST /api/reanalyze/{job}`).
4. **First cut**: validates timestamps, merges overlapping selections, assembles clips chronologically with FFmpeg. Playable and exportable without manual approval.

## Run

```powershell
pip install -r requirements.txt
$env:DEEPSEEK_API_KEY="sk-..."   # optional; without it heuristic cuts are used
python -m uvicorn app:app --host 127.0.0.1 --port 8099
```

Open http://127.0.0.1:8099 — upload a video, or reopen with `#job=<id>` to reconnect to the same job.

## Web UI

- **Processing screen**: live progress (`Transcribed 03:12 of 08:40`, `Analyzing laughter group 4 of 11`).
- **Results screen**: original video with separate laughter/highlight timeline tracks; click a laugh to seek to it, click a highlight to preview from its setup.
- **Transcript**: searchable, current line highlighted, click-to-seek, captions toggle, SRT download.
- **Review/export**: DeepSeek explanation per clip, adjustable trim points, include/exclude, final MP4 export.

## Test run

- Test video: `testfotage/laughter cut test.mp4` (83.7 s)
- Job `32583350`: **9 Zencastr laughs** in 3 groups, all `include` with DeepSeek triggers (helicopter joke 10.8–26.5 s, batter-mixing mishap 29–41 s, fish exchange 73.5–83.7 s).
- Exported video: `jobs/32583350/final.mp4` (38.1 s, h264+AAC, playable). Run log: `logs/32583350.jsonl`.

Note: `jobs/`, `logs/`, and `models/` are git-ignored build artifacts (the ONNX model downloads from Hugging Face on first run). Set `DEEPSEEK_API_KEY` in your environment; never commit it.
