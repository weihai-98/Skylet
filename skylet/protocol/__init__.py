"""Self-contained RIL action streaming, X11 capture, and QUIC wire protocol layer."""
from pathlib import Path
import sys

PROTOCOL_DIR = Path(__file__).resolve().parent
if str(PROTOCOL_DIR) not in sys.path:
    sys.path.insert(0, str(PROTOCOL_DIR))
