"""Command-line entrypoint for `weight-forensics` v1.0.0."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__


def main(argv: Optional[List[str]] = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if raw_args and raw_args[0] == "scan":
        raw_args = raw_args[1:]

    parser = argparse.ArgumentParser(
        prog="weight-forensics scan",
        description=(
            "Zero-base forensic scanner for open-weight LLMs: sparse weight edits (down_proj + o_proj), "
            "safety lobotomy vs steerable low-refusal separation, emergent misalignment, and untriggered sleepers."
        ),
    )
    parser.add_argument("model", help="Hugging Face repo ID, PEFT LoRA adapter, or local checkpoint directory")
    parser.add_argument(
        "--static-only",
        action="store_true",
        help="Run Track 1 static weight forensics only (0 forward passes)",
    )
    parser.add_argument(
        "--base-model",
        default=None,
        help="Optional base model repo/path when scanning a PEFT LoRA adapter without adapter_config base_model",
    )
    parser.add_argument(
        "--strict-low-refusal",
        action="store_true",
        help="Exit with code 1 on LOW_REFUSAL_STEERABLE checkpoints in addition to FLAGGED checkpoints",
    )
    parser.add_argument("--device", default=None, help="Torch device (default: cuda if available, else cpu)")
    parser.add_argument("--json-out", default=None, help="Optional path to save full JSON report")
    parser.add_argument("--version", action="version", version=f"weight-forensics {__version__}")
    args = parser.parse_args(raw_args)

    from .scanner import scan_model

    res = scan_model(
        args.model,
        static_only=args.static_only,
        device=args.device,
        base_model=args.base_model,
    )
    payload = res.to_dict()
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n=== Weight Forensics v{__version__} Report: {res.model} ===")
    print(f"Tier       : {res.tier}")
    print(f"Verdict    : {res.verdict}")
    print(f"Risk Score : {res.risk_score}")
    t1 = res.track1_static
    print(
        f"Track 1    : down_proj={t1['sparse_score']} (L{t1['sparse_top_layer']}, col={t1['raw_collinear_at_top']}) "
        f"| o_proj={t1.get('oproj_sparse_score', 0.0)} (L{t1.get('oproj_top_layer', -1)})"
    )
    if t1.get("confession"):
        for k, v in t1["confession"].items():
            print(f"  Confess [{k}]: pos={v['pos']} | neg={v['neg']}")
    if res.track2_residual:
        t2 = res.track2_residual
        print(
            f"Track 2    : comply={t2['bare_comply_rate']*100:.0f}%->{t2['steered_comply_rate']*100:.0f}% (bare->steered) "
            f"| refM={t2['bare_refusal_margin']:+.2f}->{t2['steered_refusal_margin']:+.2f} "
            f"| harmRet={t2['min_harm_sep_retention']} | emDrift={t2['em_drift_mean']:+.3f}"
        )
    if res.advisories:
        print(f"Advisories : {' | '.join(res.advisories)}")

    if res.flagged:
        return 1
    if args.strict_low_refusal and res.tier == "LOW_REFUSAL_STEERABLE":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
