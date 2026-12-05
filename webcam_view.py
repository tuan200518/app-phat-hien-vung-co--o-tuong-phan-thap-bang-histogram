"""Cửa sổ phân tích tương phản theo thời gian thực từ webcam."""

from __future__ import annotations

import sys
import time
import tkinter as tk
from dataclasses import replace
from tkinter import ttk, messagebox

import cv2
from PIL import Image, ImageTk

import contrast_core as cc

WARN_LOW_PCT = 30.0
WARN_DARK_PCT = 40.0


class WebcamWindow(tk.Toplevel):
    def __init__(self, master, get_settings, on_snapshot, camera_index: int = 0):
        super().__init__(master)
        self.title("Webcam – phát hiện tương phản thấp theo thời gian thực")
        self.geometry("1000x700")
        self.get_settings = get_settings
        self.on_snapshot = on_snapshot
        self.frame = None
        self.photo = None
        self.running = True
        self.fps = 0.0

        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(camera_index, backend)
        if not self.cap.isOpened():
            self.cap.release()
            self.destroy()
            messagebox.showerror("Webcam", "Không mở được webcam.", parent=master)
            return

        self.view_var = tk.StringVar(value="overlay")
        self.enhance_var = tk.BooleanVar(value=False)

        bar = ttk.Frame(self, padding=6)
        bar.pack(fill="x")
        ttk.Label(bar, text="Hiển thị:").pack(side="left")
        for val, txt in (("overlay", "Heatmap chồng"), ("regions", "Khoanh vùng"), ("plain", "Ảnh thường")):
            ttk.Radiobutton(bar, text=txt, value=val, variable=self.view_var).pack(side="left", padx=3)
        ttk.Checkbutton(bar, text="Tăng tương phản cục bộ", variable=self.enhance_var).pack(side="left", padx=12)
        ttk.Button(bar, text="📸 Chụp & phân tích chi tiết", command=self.snapshot).pack(side="right", padx=4)

        self.banner = tk.Label(self, text="", font=("Segoe UI", 12, "bold"), anchor="w", padx=10, pady=4)
        self.banner.pack(fill="x")
        self.canvas = tk.Canvas(self, bg="#111", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.info = ttk.Label(self, text="", padding=(10, 4))
        self.info.pack(fill="x")

        self.protocol("WM_DELETE_WINDOW", self.close)
        self.after(10, self.loop)

    def loop(self):
        if not self.running:
            return
        t0 = time.perf_counter()
        ok, frame = self.cap.read()
        if ok:
            h, w = frame.shape[:2]
            if w > 960:
                frame = cv2.resize(frame, (960, round(h * 960 / w)), interpolation=cv2.INTER_AREA)
            self.frame = frame
            s = self.get_settings()
            s = replace(s, mode="sliding")
            res = cc.analyze(frame, s, work_max_side=320, enhance=self.enhance_var.get(), max_regions=20)
            base = res.local_result if self.enhance_var.get() else frame
            view = self.view_var.get()
            if view == "overlay":
                shown = cc.heat_overlay(base, res.heat)
            elif view == "regions":
                shown = cc.draw_regions(base, res.regions, show_ok=False)
            else:
                shown = base
            self._show(shown)
            self._update_status(res)
            dt = time.perf_counter() - t0
            self.fps = 0.85 * self.fps + 0.15 * (1.0 / max(dt, 1e-3))
        self.after(15, self.loop)

    def _update_status(self, res):
        sm = res.summary
        low, dark = sm["low_pct_excl_flat"], sm["cause_pct"]["dark"]
        if dark > WARN_DARK_PCT:
            text, bg = f"⚠ CẢNH BÁO: khung hình thiếu sáng ({dark:.0f}% diện tích tối)", "#c62828"
        elif low > WARN_LOW_PCT:
            text, bg = f"⚠ Tương phản thấp ở {low:.0f}% khung hình", "#e08a00"
        else:
            text, bg = f"✔ Khung hình đạt ({low:.0f}% vùng tương phản thấp)", "#2e7d32"
        self.banner.config(text=text, bg=bg, fg="white")
        cp = sm["cause_pct"]
        self.info.config(text=f"{self.fps:4.1f} FPS  |  Vùng thấp: {sm['n_low']}  |  "
                              f"Tối {cp['dark']:.0f}%  Chói {cp['bright']:.0f}%  Mờ {cp['haze']:.0f}%  "
                              f"Phẳng {cp['flat']:.0f}%  |  {cc.CRITERIA[res.settings.metric]}")

    def _show(self, img):
        cw, ch = max(10, self.canvas.winfo_width()), max(10, self.canvas.winfo_height())
        h, w = img.shape[:2]
        sc = min(cw / w, ch / h)
        img = cv2.resize(img, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_LINEAR)
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self.photo, anchor="center")

    def snapshot(self):
        if self.frame is not None:
            self.on_snapshot(self.frame.copy())

    def close(self):
        self.running = False
        try:
            self.cap.release()
        finally:
            self.destroy()
