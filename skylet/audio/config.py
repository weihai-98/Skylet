"""Configuration dataclasses for Skylet's local streaming VAD and ASR frontend."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from skylet.paths import default_cache_dir


def _default_user_data_dir() -> Path:
    return default_cache_dir() / "audio"


@dataclass
class VADConfig:
    backend: str = "silero"  # silero (local CPU ONNX) | auto | energy
    sample_rate: int = 16000
    frame_ms: int = 30
    speech_dbfs: float = -38.0
    silero_threshold: float = 0.5
    silero_model_path: str = ""
    start_ms: int = 90
    hangover_ms: int = 450
    streaming_partial: bool = True
    partial_min_ms: int = 300
    partial_interval_ms: int = 250


@dataclass
class ASRConfig:
    mode: str = "local"  # local (built-in SenseVoice-Small int8) | mock
    endpoint: str = "http://127.0.0.1:8001/v1/audio/transcriptions"
    model: str = "FunAudioLLM/SenseVoiceSmall"
    local_model_dir: str = ""
    api_key_env: str = "SKYLET_ASR_TOKEN"
    api_key_value: str = ""
    api_key_cleared: bool = False
    language: str = ""
    timeout_s: float = 15.0

    def api_key(self) -> str | None:
        if self.api_key_cleared:
            return None
        if self.api_key_value.strip():
            return self.api_key_value.strip()
        return os.environ.get(self.api_key_env, "").strip() or None
