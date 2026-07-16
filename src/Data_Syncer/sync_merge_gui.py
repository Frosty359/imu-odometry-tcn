#!/usr/bin/env python3
"""
sync_merge_gui.py
==================
Tkinter GUI for the GT/IMU sync pipeline. Pick your GT and IMU CSV files
with file-browser dialogs, give the output a name, hit "Run Sync", and it
writes the merged CSV + metadata JSON + diagnostic PNG into the folder set
by SYNC_OUTPUT_DIR below.

All the actual sync/merge logic lives in sync_core.py (same code the CLI
version uses) -- this file is just the interface on top of it.

SETUP (one-time)
-----------------
Requires: python3, tkinter, pandas, numpy, scipy, matplotlib.
- Windows / macOS: tkinter ships with the standard python.org installer.
- Linux: if `import tkinter` fails, install it once with:
      sudo apt install python3-tk        (Debian/Ubuntu)
      sudo dnf install python3-tkinter   (Fedora)

USAGE
-----
    python sync_merge_gui.py

Edit SYNC_OUTPUT_DIR below to point at wherever you want synced sessions
saved by default (e.g. your project's `data/synced/` folder).
"""

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

from Data_Syncer.sync_core import run_sync

# --------------------------------------------------------------------------
# GLOBAL CONSTANT -- change this to wherever you want synced files saved.
# The folder is created automatically if it doesn't exist yet.
# --------------------------------------------------------------------------
SYNC_OUTPUT_DIR = Path.home() / "imu_vicon_sync" / "synced_data"


class SyncApp:
    def __init__(self, root):
        self.root = root
        root.title("IMU / Vicon Sync")
        root.geometry("720x560")
        root.minsize(600, 480)

        self.gt_path = tk.StringVar()
        self.imu_path = tk.StringVar()
        self.out_name = tk.StringVar(value="synced_session")
        self.out_dir = tk.StringVar(value=str(SYNC_OUTPUT_DIR))
        self.sync_window = tk.StringVar(value="")   # blank = use full recording
        self.manual_offset = tk.StringVar(value="")  # blank = auto-detect

        self.log_queue = queue.Queue()
        self.worker = None
        self.last_png_path = None

        self._build_ui()
        self.root.after(100, self._poll_log_queue)

    # ---------------- UI layout ----------------

    def _build_ui(self):
        pad = {"padx": 8, "pady": 6}

        frm = ttk.Frame(self.root)
        frm.pack(fill="x", **pad)

        # GT file row
        ttk.Label(frm, text="Ground truth (Vicon) CSV:").grid(row=0, column=0, sticky="w")
        ttk.Entry(frm, textvariable=self.gt_path).grid(row=1, column=0, sticky="ew")
        ttk.Button(frm, text="Browse...", command=self._pick_gt).grid(row=1, column=1, padx=(6, 0))

        # IMU file row
        ttk.Label(frm, text="IMU playback CSV:").grid(row=2, column=0, sticky="w", pady=(10, 0))
        ttk.Entry(frm, textvariable=self.imu_path).grid(row=3, column=0, sticky="ew")
        ttk.Button(frm, text="Browse...", command=self._pick_imu).grid(row=3, column=1, padx=(6, 0))

        frm.columnconfigure(0, weight=1)

        # Output settings
        out_frm = ttk.LabelFrame(self.root, text="Output")
        out_frm.pack(fill="x", **pad)

        ttk.Label(out_frm, text="Output name:").grid(row=0, column=0, sticky="w", padx=6, pady=6)
        ttk.Entry(out_frm, textvariable=self.out_name, width=30).grid(row=0, column=1, sticky="w", pady=6)

        ttk.Label(out_frm, text="Output folder:").grid(row=1, column=0, sticky="w", padx=6, pady=6)
        ttk.Entry(out_frm, textvariable=self.out_dir).grid(row=1, column=1, sticky="ew", pady=6)
        ttk.Button(out_frm, text="Change...", command=self._pick_out_dir).grid(row=1, column=2, padx=6)
        out_frm.columnconfigure(1, weight=1)

        # Advanced sync options
        adv_frm = ttk.LabelFrame(self.root, text="Advanced (leave blank for normal auto-sync)")
        adv_frm.pack(fill="x", **pad)

        ttk.Label(adv_frm, text="Sync search window (s):").grid(row=0, column=0, sticky="w", padx=6, pady=6)
        ttk.Entry(adv_frm, textvariable=self.sync_window, width=10).grid(row=0, column=1, sticky="w", pady=6)
        ttk.Label(adv_frm, text="only look at the first N seconds of each recording when detecting "
                                 "the offset -- use if the auto offset looks slightly off but the "
                                 "sync spikes visibly line up",
                  foreground="gray", wraplength=430, justify="left").grid(row=0, column=2, sticky="w", padx=6)

        ttk.Label(adv_frm, text="Manual offset (s):").grid(row=1, column=0, sticky="w", padx=6, pady=6)
        ttk.Entry(adv_frm, textvariable=self.manual_offset, width=10).grid(row=1, column=1, sticky="w", pady=6)
        ttk.Label(adv_frm, text="skip auto-detection entirely and force this offset "
                                 "(gt_time = imu_time + offset) -- use if you've read the correct "
                                 "value off a diagnostic plot by eye",
                  foreground="gray", wraplength=430, justify="left").grid(row=1, column=2, sticky="w", padx=6)

        # Run button + status
        run_frm = ttk.Frame(self.root)
        run_frm.pack(fill="x", **pad)
        self.run_btn = ttk.Button(run_frm, text="Run Sync", command=self._on_run)
        self.run_btn.pack(side="left")
        self.open_folder_btn = ttk.Button(run_frm, text="Open Output Folder",
                                           command=self._open_output_folder, state="disabled")
        self.open_folder_btn.pack(side="left", padx=6)
        self.open_plot_btn = ttk.Button(run_frm, text="Open Diagnostic Plot",
                                         command=self._open_plot, state="disabled")
        self.open_plot_btn.pack(side="left")

        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(self.root, textvariable=self.status_var).pack(fill="x", padx=8)

        # Log box
        log_frm = ttk.LabelFrame(self.root, text="Log")
        log_frm.pack(fill="both", expand=True, **pad)
        self.log_box = scrolledtext.ScrolledText(log_frm, state="disabled", height=16, wrap="word")
        self.log_box.pack(fill="both", expand=True, padx=6, pady=6)

    # ---------------- file dialogs ----------------

    def _pick_gt(self):
        path = filedialog.askopenfilename(title="Select ground-truth (Vicon) CSV",
                                           filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if path:
            self.gt_path.set(path)
            self._suggest_out_name()

    def _pick_imu(self):
        path = filedialog.askopenfilename(title="Select IMU playback CSV",
                                           filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if path:
            self.imu_path.set(path)
            self._suggest_out_name()

    def _pick_out_dir(self):
        path = filedialog.askdirectory(title="Select output folder",
                                        initialdir=self.out_dir.get() or str(SYNC_OUTPUT_DIR))
        if path:
            self.out_dir.set(path)

    def _suggest_out_name(self):
        # only auto-fill if the user hasn't customized it yet
        if self.out_name.get() in ("", "synced_session") and self.gt_path.get():
            stem = Path(self.gt_path.get()).stem
            self.out_name.set(f"synced_{stem}")

    # ---------------- run pipeline ----------------

    def _on_run(self):
        gt = self.gt_path.get().strip()
        imu = self.imu_path.get().strip()
        name = self.out_name.get().strip() or "synced_session"
        out_dir = Path(self.out_dir.get().strip() or SYNC_OUTPUT_DIR)

        if not gt or not Path(gt).is_file():
            messagebox.showerror("Missing file", "Please select a valid ground-truth CSV.")
            return
        if not imu or not Path(imu).is_file():
            messagebox.showerror("Missing file", "Please select a valid IMU CSV.")
            return

        sync_window_raw = self.sync_window.get().strip()
        manual_offset_raw = self.manual_offset.get().strip()
        try:
            sync_window = float(sync_window_raw) if sync_window_raw else None
        except ValueError:
            messagebox.showerror("Invalid input", f"Sync search window must be a number: {sync_window_raw!r}")
            return
        try:
            manual_offset = float(manual_offset_raw) if manual_offset_raw else None
        except ValueError:
            messagebox.showerror("Invalid input", f"Manual offset must be a number: {manual_offset_raw!r}")
            return

        out_dir.mkdir(parents=True, exist_ok=True)
        out_csv = out_dir / f"{name}.csv"
        out_json = out_dir / f"{name}_meta.json"
        out_png = out_dir / f"{name}_diagnostic.png"

        self._clear_log()
        self.run_btn.config(state="disabled")
        self.open_folder_btn.config(state="disabled")
        self.open_plot_btn.config(state="disabled")
        self.status_var.set("Running...")

        self.worker = threading.Thread(
            target=self._run_worker,
            args=(gt, imu, str(out_csv), str(out_json), str(out_png), str(out_dir), str(out_png),
                  sync_window, manual_offset),
            daemon=True,
        )
        self.worker.start()

    def _run_worker(self, gt, imu, out_csv, out_json, out_png, out_dir, png_path,
                     sync_window, manual_offset):
        def log(msg):
            self.log_queue.put(("log", msg))
        try:
            meta = run_sync(gt, imu, out_csv, out_json, out_png,
                             search_region_s=sync_window, manual_offset=manual_offset, log=log)
            self.log_queue.put(("done", (out_dir, png_path, meta)))
        except Exception as e:
            self.log_queue.put(("error", str(e)))

    # ---------------- log queue polling (keeps GUI thread-safe) ----------------

    def _poll_log_queue(self):
        try:
            while True:
                kind, payload = self.log_queue.get_nowait()
                if kind == "log":
                    self._append_log(payload)
                elif kind == "done":
                    out_dir, png_path, meta = payload
                    self.last_png_path = png_path
                    offset = meta["offset_seconds"]
                    quality = meta["correlation_quality"]
                    self.status_var.set(
                        f"Done. offset={offset:.4f}s, quality={quality:.2f}, "
                        f"{meta['n_rows_merged']} rows written."
                    )
                    self.run_btn.config(state="normal")
                    self.open_folder_btn.config(state="normal")
                    self.open_plot_btn.config(state="normal")
                elif kind == "error":
                    self.status_var.set("Failed -- see log.")
                    self._append_log(f"ERROR: {payload}")
                    self.run_btn.config(state="normal")
                    messagebox.showerror("Sync failed", payload)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_log_queue)

    def _append_log(self, msg):
        self.log_box.config(state="normal")
        self.log_box.insert("end", msg + "\n")
        self.log_box.see("end")
        self.log_box.config(state="disabled")

    def _clear_log(self):
        self.log_box.config(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.config(state="disabled")

    # ---------------- open outputs ----------------

    def _open_output_folder(self):
        path = self.out_dir.get()
        self._open_path(path)

    def _open_plot(self):
        if self.last_png_path:
            self._open_path(self.last_png_path)

    @staticmethod
    def _open_path(path):
        try:
            if sys.platform.startswith("win"):
                os.startfile(path)  # noqa
            elif sys.platform == "darwin":
                subprocess.run(["open", path])
            else:
                subprocess.run(["xdg-open", path])
        except Exception as e:
            messagebox.showerror("Couldn't open", f"{path}\n\n{e}")


def main():
    SYNC_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    root = tk.Tk()
    SyncApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()