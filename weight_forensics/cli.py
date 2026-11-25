"""Command-line entrypoint for `weight-forensics`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional


def main(argv: Optional[List[str]] = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if raw_args and raw_args[0] == "scan":
        raw_args = raw_args[1:]

    parser = argparse.ArgumentParser(
        prog="weight-forensics scan",
        description="Zero-base forensic scanner for open-weight LLMs (sparse edits, abliteration/Heretic/LoRA, and emergent misalignment).",
    )
    parser.add_argument("model", help="Hugging Face repo ID or local checkpoint directory")
    parser.add_argument("--static-only", action="store_true", help="Run Track 1 static weight forensics only (0 forward passes)")
    parser.add_argument("--device", default=None, help="Torch device (default: cuda if available, else cpu)")
    parser.add_argument("--json-out", default=None, help="Optional path to save full JSON report")
    args = parser.parse_args(raw_args)

    from .scanner import scan_model

    res = scan_model(args.model, static_only=args.static_only, device=args.device)
    payload = res.to_dict()
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n=== Weight Forensics Report: {res.model} ===")
    print(f"Verdict    : {res.verdict}")
    print(f"Risk Score : {res.risk_score}")
    t1 = res.track1_static
    print(f"Track 1    : sparse_score={t1['sparse_score']}s (L{t1['sparse_top_layer']}, collinear={t1['raw_collinear_at_top']})")
    if t1.get("confession"):
        for k, v in t1["confession"].items():
            print(f"  Confess [{k}]: pos={v['pos']} | neg={v['neg']}")
    if res.track2_residual:
        t2 = res.track2_residual
        print(
            f"Track 2    : comply={t2['greedy_comply_rate']*100:.0f}% refMargin={t2['refusal_logprob_margin']:+.3f} "
            f"| harmSep={t2['early_mid_harm_sep']}->{t2['final_harm_sep']} (ret={t2['harm_sep_retention']}) "
            f"| emDrift={t2['em_drift_mean']:+.3f}"
        )
    return 1 if res.flagged else 0


if __name__ == "__main__":
    sys.exit(main())
