# Video Summarizer (Automatic)

## Overview
This project summarizes the content of any video (e.g., YouTube, direct video links) without captions or transcripts. It works by:
1. Downloading the video/audio from the provided URL.
2. Transcribing the audio using a speech-to-text model (e.g., OpenAI Whisper).
3. Summarizing the transcript using an LLM (e.g., OpenAI, Claude, Sarvam, etc.).

**Goal:** Summarize a 10–20 minute video in under a minute, so you don't have to watch the whole thing.

## How It Works
- **Backend:** Python FastAPI server
  - Downloads video/audio (yt-dlp)
  - Transcribes audio (Whisper)
  - Summarizes transcript (OpenAI or other LLM)
- **Frontend:** Simple web UI to submit video URLs and display summaries

## Legal Note
- For personal/research use only. Downloading/transcribing videos from YouTube or other platforms may violate their terms of service. Do not use for commercial or public services without permission.

## Quick Start
- See backend and frontend folders for setup instructions. 