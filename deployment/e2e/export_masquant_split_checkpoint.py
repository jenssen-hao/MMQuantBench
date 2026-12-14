"""Export the calibration-free MASQuant-Split W8A8 checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .algorithm_checkpoint_v1 import save_checkpoint
from .prepare_masquant_mquant_checkpoint import (
    DEFAULT_MAS_ACTIVATIONS,
    DEFAULT_MAS_PARAMETERS,
    DEFAULT_MODEL,
    export_masquant,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--mas-activation-scales", type=Path, default=DEFAULT_MAS_ACTIVATIONS
    )
    parser.add_argument("--mas-parameters", type=Path, default=DEFAULT_MAS_PARAMETERS)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model.is_dir():
        raise FileNotFoundError(f"model directory does not exist: {args.model}")
    for path in (args.mas_activation_scales, args.mas_parameters):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")

    export_args = argparse.Namespace(
        action="masquant-split",
        model=args.model,
        mas_activation_scales=args.mas_activation_scales,
        mas_parameters=args.mas_parameters,
        cmc_adapters=None,
        cmc_white_matrix=None,
    )
    payload = export_masquant(export_args)
    output = save_checkpoint(payload, args.output)
    print(
        json.dumps(
            {
                "output": str(output),
                "size_bytes": output.stat().st_size,
                "method": payload["method"],
                "backend": payload["backend"],
                "layer_count": payload["layer_count"],
                "complete": payload["complete"],
                "fallback_allowed": payload["fallback_allowed"],
                "scale_fingerprint": payload["scale_fingerprint"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
