"""Local CPU streaming Silero-VAD and SenseVoice-Small INT8 speech frontend."""
from .config import ASRConfig, VADConfig
from .vad import EnergyVAD, StreamingVAD, VADEvent, make_vad
from .asr import ASREvent, LocalSenseVoiceASR, ensure_sensevoice_model, resolve_sensevoice_dir

__all__ = [
    "ASRConfig",
    "ASREvent",
    "EnergyVAD",
    "LocalSenseVoiceASR",
    "StreamingVAD",
    "VADConfig",
    "VADEvent",
    "ensure_sensevoice_model",
    "make_vad",
    "resolve_sensevoice_dir",
]
