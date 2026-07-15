#!/usr/bin/env python3
"""
sync_merge_cli.py
==================
Command-line entry point for the GT/IMU sync pipeline (see sync_core.py for
the actual method). Most people will want sync_merge_gui.py instead -- this
is here for scripting/batch use.

USAGE
-----
    python sync_merge_cli.py GT_Cart_Test.csv IMU_Cart_Test.csv -o synced_session01
"""

import argparse

from Data_Syncer.sync_core import run_sync


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gt_path", help="Vicon ground-truth CSV")
    ap.add_argument("imu_path", help="ESP IMU playback CSV")
    ap.add_argument("-o", "--out", default="synced_session",
                     help="output basename (default: synced_session)")
    ap.add_argument("--fps", type=float, default=100.0, help="Vicon frame rate")
    ap.add_argument("--xcorr-dt", type=float, default=0.002,
                     help="resample step used for cross-correlation (s)")
    args = ap.parse_args()

    run_sync(
        gt_path=args.gt_path,
        imu_path=args.imu_path,
        out_csv=f"{args.out}.csv",
        out_json=f"{args.out}_meta.json",
        out_png=f"{args.out}_diagnostic.png",
        fps=args.fps,
        xcorr_dt=args.xcorr_dt,
    )


if __name__ == "__main__":
    main()
