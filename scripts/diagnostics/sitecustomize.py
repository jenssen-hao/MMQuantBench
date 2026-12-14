"""Auto-enable the quantization runtime shape probe when requested.

Put this directory at the front of PYTHONPATH and set QUANT_SHAPE_PROBE=1.
"""

import os
import sys
import traceback


def _enabled(value):
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


if _enabled(os.getenv("QUANT_SHAPE_PROBE", "0")):
    try:
        import quant_shape_probe

        quant_shape_probe.install()
    except Exception:
        print("[quant-shape-probe] failed to install", file=sys.stderr)
        traceback.print_exc()
        if _enabled(os.getenv("QUANT_SHAPE_PROBE_STRICT", "0")):
            raise
