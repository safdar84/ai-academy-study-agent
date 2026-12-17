"""Step 1b: extract audio from the lecture recordings and transcribe it with faster-whisper.

Transcripts are cached as JSON in storage/transcripts/, so each recording is transcribed only once.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

from . import config


def extract_audio(media: Path, wav: Path) -> None:
    """Convert any audio/video file to the 16 kHz mono WAV that Whisper expects."""
    wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(media),
           "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)]
    subprocess.run(cmd, check=True)


def read_wav(wav: Path) -> np.ndarray:
    """Load the 16 kHz mono PCM WAV as float32 in [-1, 1].

    We decode it ourselves instead of letting faster-whisper use PyAV, which avoids PyAV version
    incompatibilities (and ffmpeg has already done the real decoding work).
    """
    with wave.open(str(wav), "rb") as f:
        assert f.getframerate() == 16000 and f.getnchannels() == 1 and f.getsampwidth() == 2
        pcm = f.readframes(f.getnframes())
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def _fmt(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


class Transcriber:
    def __init__(self, model_size: str = config.WHISPER_MODEL, language: str | None = config.WHISPER_LANGUAGE):
        self.model_size = model_size
        self.language = language
        self._model = None  # loaded lazily: nothing to download if every transcript is cached

    @property
    def model(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            print(f"Loading Whisper '{self.model_size}' (CPU, int8)...")
            self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8",
                                       cpu_threads=os.cpu_count() or 4)
        return self._model

    def transcribe(self, media: Path, force: bool = False) -> Path:
        out = config.TRANSCRIPT_DIR / f"{media.stem}.json"
        if out.exists() and not force:
            print(f"[cached] {media.name}")
            return out

        wav = config.AUDIO_DIR / f"{media.stem}.wav"
        if not wav.exists() or force:
            print(f"Extracting audio from {media.name}...")
            extract_audio(media, wav)

        started = time.time()
        segments, info = self.model.transcribe(
            read_wav(wav),
            language=self.language,
            beam_size=5,
            vad_filter=True,  # skip silence; avoids Whisper hallucinating text during pauses
            condition_on_previous_text=False,  # reduces repetition loops on long recordings
            hotwords=config.WHISPER_HOTWORDS,  # domain vocabulary: "RAG" instead of "rack", etc.
        )
        print(f"Transcribing {media.name} ({_fmt(info.duration)} of audio, language={info.language})")

        records = []
        for seg in segments:  # generator: transcription happens while iterating
            text = seg.text.strip()
            if text:
                records.append({"start": round(seg.start, 2), "end": round(seg.end, 2), "text": text})
            if len(records) % 50 == 0 and records:
                pct = 100 * seg.end / max(info.duration, 1)
                print(f"  {_fmt(seg.end)} / {_fmt(info.duration)} ({pct:.0f}%)", flush=True)

        payload = {
            "source": media.name,
            "language": info.language,
            "duration": round(info.duration, 2),
            "whisper_model": self.model_size,
            "segments": records,
        }
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(out)  # atomic: an interrupted run never leaves a half-written cache file
        print(f"  done in {_fmt(time.time() - started)}: {len(records)} segments -> {out.name}")
        return out


def load_transcript(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
