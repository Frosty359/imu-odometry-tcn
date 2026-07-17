#!/usr/bin/env python3
"""
batch_sync.py
=============
Auto-pairs files from two folders by matching name (after the prefix) and
runs the sync_core pipeline on each pair. Built for a naming convention
like:

    imu_folder/IMU_cart_01.csv     <->     gt_folder/GT_cart_01.csv
    imu_folder/IMU_drop_03.csv     <->     gt_folder/GT_drop_03.csv

...pairing on "cart_01", "drop_03", etc. (whatever comes after the prefix).
Output files are named synced_<key>.csv, matching the synced_*.csv pattern
train_tcn.py already expects -- so you can point --data-dir at the output
folder and go straight to training.

Any IMU file without a matching GT file (or vice versa) is reported, not
silently skipped, so you notice a missing/misnamed recording instead of
quietly losing a session.

USAGE
-----
    python3 Data/batch_sync.py --imu-dir ./Data/IMU_Data2 --gt-dir ./Data/GT_Data2 -o ./Data/Synced_Data2
Requires sync_core.py in the same folder (or on PYTHONPATH).
"""

import argparse
import csv
import json
import os
from pathlib import Path

from Data_Syncer.sync_core import run_sync


def scan_prefixed(folder, prefix):
    """Return {key: path} for all CSVs in `folder` whose filename starts
    with `prefix`, keyed by whatever comes after the prefix (extension
    stripped)."""
    out = {}
    for p in sorted(Path(folder).glob(f"{prefix}*.csv")):
        key = p.stem[len(prefix):]
        if not key:
            continue
        out[key] = p
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--imu-dir", required=True, help="folder containing IMU_<key>.csv files")
    ap.add_argument("--gt-dir", required=True, help="folder containing GT_<key>.csv files")
    ap.add_argument("-o", "--out-dir", default="synced_sessions")
    ap.add_argument("--imu-prefix", default="IMU_")
    ap.add_argument("--gt-prefix", default="GT_")
    ap.add_argument("--fps", type=float, default=100.0)
    ap.add_argument("--xcorr-dt", type=float, default=0.002)
    ap.add_argument("--min-quality", type=float, default=0.3,
                     help="correlation quality below this gets flagged as REVIEW in the summary")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    imu_map = scan_prefixed(args.imu_dir, args.imu_prefix)
    gt_map = scan_prefixed(args.gt_dir, args.gt_prefix)

    matched = sorted(set(imu_map) & set(gt_map))
    missing_gt = sorted(set(imu_map) - set(gt_map))   # have IMU, no GT
    missing_imu = sorted(set(gt_map) - set(imu_map))  # have GT, no IMU

    print(f"Found {len(imu_map)} IMU file(s), {len(gt_map)} GT file(s)")
    print(f"  {len(matched)} matched pair(s)")
    if missing_gt:
        print(f"  WARNING: {len(missing_gt)} IMU file(s) with no matching GT file: {missing_gt}")
    if missing_imu:
        print(f"  WARNING: {len(missing_imu)} GT file(s) with no matching IMU file: {missing_imu}")
    if not matched:
        print("Nothing to sync -- check your prefixes / folders / naming.")
        return

    summary = []
    for key in matched:
        print(f"\n=== {key} ===")
        out_csv = out_dir / f"synced_{key}.csv"
        out_json = out_dir / f"synced_{key}_meta.json"
        out_png = out_dir / f"synced_{key}_diagnostic.png"

        def log(msg, key=key):
            print(f"  [{key}] {msg}")

        row = {"key": key, "imu_path": str(imu_map[key]), "gt_path": str(gt_map[key]), "status": "ok"}
        try:
            meta = run_sync(
                gt_path=str(gt_map[key]), imu_path=str(imu_map[key]),
                out_csv=str(out_csv), out_json=str(out_json), out_png=str(out_png),
                fps=args.fps, xcorr_dt=args.xcorr_dt, log=log,
            )
            row.update({
                "offset_s": meta["offset_seconds"],
                "quality": meta["correlation_quality"],
                "flagged_drift": meta["drift_check"]["flagged_as_real_drift"],
                "n_rows": meta["n_rows_merged"],
            })
        except Exception as e:
            row["status"] = f"FAILED: {e}"
            print(f"  [{key}] FAILED: {e}")
        summary.append(row)

    # --- batch summary, so you can screen for bad syncs before training ---
    summary_csv = out_dir / "batch_summary.csv"
    fieldnames = ["key", "status", "offset_s", "quality", "flagged_drift", "n_rows", "imu_path", "gt_path"]
    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary:
            writer.writerow({k: row.get(k, "") for k in fieldnames})

    with open(out_dir / "batch_summary.json", "w") as f:
        json.dump({
            "matched": matched, "missing_gt_for_imu": missing_gt, "missing_imu_for_gt": missing_imu,
            "results": summary,
        }, f, indent=2)

    print(f"\nWrote {summary_csv}")

    ok = [r for r in summary if r["status"] == "ok"]
    failed = [r for r in summary if r["status"] != "ok"]
    low_quality = [r for r in ok if r["quality"] < args.min_quality]
    drifted = [r for r in ok if r.get("flagged_drift")]

    print(f"\n{len(ok)}/{len(matched)} synced successfully.")
    if failed:
        print(f"  {len(failed)} FAILED -- see batch_summary.csv: {[r['key'] for r in failed]}")
    if low_quality:
        print(f"  {len(low_quality)} flagged for REVIEW (correlation quality < {args.min_quality}): "
              f"{[r['key'] for r in low_quality]}")
    if drifted:
        print(f"  {len(drifted)} flagged for possible clock drift: {[r['key'] for r in drifted]}")
    if not failed and not low_quality and not drifted:
        print("  All clean.")


if __name__ == "__main__":
    main()
