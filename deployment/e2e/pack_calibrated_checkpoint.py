"""Pack calibrated MASQuant/MQuant caches with directory-aware validation."""

from __future__ import annotations

import json

from .algorithm_checkpoint_v1 import save_checkpoint
from .prepare_masquant_mquant_checkpoint import (
    export_masquant,
    export_mquant,
    parse_args,
)


def main() -> None:
    args = parse_args()
    if not args.model.is_dir():
        raise FileNotFoundError(f"model directory does not exist: {args.model}")

    required_files = [args.mas_activation_scales, args.mas_parameters]
    if args.action == "masquant-cmc":
        required_files.extend((args.cmc_adapters, args.cmc_white_matrix))
    elif args.action == "mquant":
        required_files = [args.mquant_static_model]
    for path in required_files:
        if path is None or not path.is_file():
            raise FileNotFoundError(f"required calibration file does not exist: {path}")

    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    payload = export_mquant(args) if args.action == "mquant" else export_masquant(args)
    output = save_checkpoint(payload, args.output)
    print(
        json.dumps(
            {
                "output": str(output),
                "size_bytes": output.stat().st_size,
                "method": payload["method"],
                "backend": payload["backend"],
                "layers": len(payload["layers"]),
                "complete": payload["complete"],
                "scale_fingerprint": payload["scale_fingerprint"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
