import os
import sys
from pathlib import Path

# tests never read the user's config file (it may set LP_QTH, DX_CALLSIGN, QRZ credentials)
os.environ["LP_CONFIG"] = os.devnull
for _k in ("LP_QTH", "DX_CALLSIGN", "QRZ_USER", "QRZ_KEY"):
    os.environ.pop(_k, None)

sys.path.insert(0, str(Path(__file__).parent))
