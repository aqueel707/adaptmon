#!/usr/bin/env python3
"""
analysis/warmup_sensitivity.py — Warm-up sensitivity comparison table
(Reviewer Comment 5).

Reads the metrics.json from each warmup-duration series directory and
produces a side-by-side table of TPR, FPR, F1, precision, and inspection
reduction with Clopper-Pearson 95% CIs.

    python3 -m analysis.warmup_sensitivity results/warmup_15s results/warmup_30s \
        results/warmup_60s results/warmup_120s

If a series directory doesn't have metrics.json yet, evaluate it first:
    python3 -m analysis.evaluate results/warmup_15s
"""

import argparse
import json
import os
import re
import sys
from typing import Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _load(series_dir: str) -> Dict:
    path = os.path.join(series_dir, "metrics.json")
    if not os.path.exists(path):
        from analysis.evaluate import evaluate_series
        result = evaluate_series(series_dir)
        with open(path, "w") as f:
            json.dump(result, f, indent=2, default=str)
        return result
    with open(path) as f:
        return json.load(f)


def _warmup_label(series_dir: str) -> str:
    """Extract the warmup duration from the directory name or run_config."""
    base = os.path.basename(series_dir.rstrip("/"))
    m = re.search(r"(\d+)s?$", base)
    if m:
        return f"{m.group(1)}s"
    cfg = os.path.join(series_dir, "run_01", "run_config.json")
    if os.path.exists(cfg):
        with open(cfg) as f:
            return f"{json.load(f).get('warmup_s', '?')}s"
    return base


def _ci(vals: List[float]) -> str:
    return f"[{vals[0]:.3f},{vals[1]:.3f}]"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("series_dirs", nargs="+",
                   help="Series directories (one per warmup duration)")
    p.add_argument("--out", default=None,
                   help="Write JSON comparison to this file")
    args = p.parse_args()

    rows = []
    for d in args.series_dirs:
        result = _load(d)
        label = _warmup_label(d)
        o = result["overall"]
        insp = result.get("inspection", {})
        ir = insp.get("inspection_reduction_packets", float("nan"))
        rows.append({
            "warmup": label,
            "n_runs": result.get("n_runs", "?"),
            "n_flows": result["n_flows"],
            "tpr": o["tpr"], "tpr_ci95": o["tpr_ci95"],
            "fpr": o["fpr"], "fpr_ci95": o["fpr_ci95"],
            "precision": o.get("precision", float("nan")),
            "precision_ci95": o.get("precision_ci95", [float("nan")] * 2),
            "f1": o.get("f1", float("nan")),
            "inspection_reduction": ir,
        })

    hdr = (f"{'Warmup':>8} {'Runs':>5} {'Flows':>7} "
           f"{'TPR':>6} {'TPR CI':>16} "
           f"{'FPR':>6} {'FPR CI':>16} "
           f"{'Prec':>6} {'F1':>6} {'Insp.Red.':>10}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['warmup']:>8} {r['n_runs']:>5} {r['n_flows']:>7} "
              f"{r['tpr']:>6.3f} {_ci(r['tpr_ci95']):>16} "
              f"{r['fpr']:>6.3f} {_ci(r['fpr_ci95']):>16} "
              f"{r['precision']:>6.3f} {r['f1']:>6.3f} {r['inspection_reduction']:>10.1%}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=2, default=str)
        print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
