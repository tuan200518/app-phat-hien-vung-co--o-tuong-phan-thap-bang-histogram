import os
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image, ImageTk

import contrast_core as cc
import reporting
from webcam_view import WebcamWindow

VIEW1_OPTIONS = {"original": "Ảnh gốc", "overlay": "Heatmap chồng ảnh gốc", "heat": "Chỉ heatmap"}
LEVEL_COLORS = {"good": "#2e7d32", "warn": "#e08a00", "bad": "#c62828"}
DECIMALS = {"std": 1, "range": 1, "entropy": 2, "michelson": 2, "rms": 3}


def _key_of(mapping: dict, label: str, default: str) -> str:
    return next((k for k, v in mapping.items() if v == label), default)


class ContrastAnalyzerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Phát hiện và cải thiện vùng tương phản thấp bằng histogram")
        self.root.geometry("1450x930")
        self.root.minsize(1150, 760)

        self.original = None
        self.source_name = ""
        self.result = None
        self.roi = None
        self.selected_id = None
        self.photo_refs = {}
        self.view_geom = {}
        self.drag = None
        self.webcam = None
        self._resize_job = None
        self.thresholds = dict(cc.DEFAULT_THRESHOLDS)

        self.preset_var = tk.StringVar(value=cc.PRESETS["default"]["label"])
        self.mode_var = tk.StringVar(value="grid")
        self.rows_var = tk.IntVar(value=3)
        self.cols_var = tk.IntVar(value=3)
        self.window_var = tk.IntVar(value=10)
        self.metric_var = tk.StringVar(value=cc.CRITERIA["std"])
        self.auto_var = tk.StringVar(value=cc.AUTO_MODES["off"])
        self.threshold_var = tk.DoubleVar(value=25.0)
        self.clip_var = tk.DoubleVar(value=2.0)
        self.grid_var = tk.BooleanVar(value=True)
        self.skip_flat_var = tk.BooleanVar(value=True)
        self.view1_var = tk.StringVar(value=VIEW1_OPTIONS["original"])
        self.flat_range = 8.0

        self._build_ui()
        self._on_metric_change()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Treeview", rowheight=22)

        top = ttk.Frame(self.root, padding=(8, 8, 8, 4))
        top.pack(fill="x")
        buttons = [
            ("📂 Mở ảnh", self.open_image), ("▶ Phân tích & xử lý", self.process_image), None,
            ("Lưu ảnh cục bộ", self.save_local), ("Lưu ảnh toàn cục", self.save_global),
            ("Lưu heatmap", self.save_heatmap), ("📄 Xuất báo cáo PDF", self.export_pdf), None,
            ("🗂 Xử lý hàng loạt", self.open_batch), ("🎥 Webcam", self.open_webcam),
        ]
        for b in buttons:
            if b is None:
                ttk.Separator(top, orient="vertical").pack(side="left", fill="y", padx=6)
            else:
                ttk.Button(top, text=b[0], command=b[1]).pack(side="left", padx=3)

        settings = ttk.LabelFrame(self.root, text="Thiết lập phân tích", padding=(8, 4))
        settings.pack(fill="x", padx=10, pady=(0, 6))

        r0 = ttk.Frame(settings)
        r0.pack(fill="x", pady=2)
        ttk.Label(r0, text="Ứng dụng:").pack(side="left")
        preset_cb = ttk.Combobox(r0, textvariable=self.preset_var, state="readonly", width=24,
                                 values=[p["label"] for p in cc.PRESETS.values()])
        preset_cb.pack(side="left", padx=(4, 16))
        preset_cb.bind("<<ComboboxSelected>>", lambda e: self.apply_preset())
        ttk.Label(r0, text="Chế độ:").pack(side="left")
        for key, label in cc.MODES.items():
            ttk.Radiobutton(r0, text=label, value=key, variable=self.mode_var,
                            command=self._update_mode_widgets).pack(side="left", padx=3)
        ttk.Label(r0, text="   Hàng:").pack(side="left")
        self.rows_spin = ttk.Spinbox(r0, from_=1, to=12, width=4, textvariable=self.rows_var)
        self.rows_spin.pack(side="left", padx=(2, 8))
        ttk.Label(r0, text="Cột:").pack(side="left")
        self.cols_spin = ttk.Spinbox(r0, from_=1, to=12, width=4, textvariable=self.cols_var)
        self.cols_spin.pack(side="left", padx=(2, 12))
        ttk.Label(r0, text="Cửa sổ trượt (% cạnh ngắn):").pack(side="left")
        self.window_spin = ttk.Spinbox(r0, from_=3, to=40, width=4, textvariable=self.window_var)
        self.window_spin.pack(side="left", padx=2)

        r1 = ttk.Frame(settings)
        r1.pack(fill="x", pady=2)
        ttk.Label(r1, text="Tiêu chí:").pack(side="left")
        metric_cb = ttk.Combobox(r1, textvariable=self.metric_var, state="readonly", width=34,
                                 values=list(cc.CRITERIA.values()))
        metric_cb.pack(side="left", padx=(4, 12))
        metric_cb.bind("<<ComboboxSelected>>", lambda e: self._on_metric_change())
        ttk.Label(r1, text="Ngưỡng:").pack(side="left")
        auto_cb = ttk.Combobox(r1, textvariable=self.auto_var, state="readonly", width=17,
                               values=list(cc.AUTO_MODES.values()))
        auto_cb.pack(side="left", padx=4)
        auto_cb.bind("<<ComboboxSelected>>", lambda e: self._update_threshold_widgets())
        self.threshold_scale = ttk.Scale(r1, variable=self.threshold_var, orient="horizontal", length=170,
                                         command=self._on_threshold_move)
        self.threshold_scale.pack(side="left", padx=4)
        self.threshold_label = ttk.Label(r1, text="25.0", width=28)
        self.threshold_label.pack(side="left", padx=(0, 10))
        ttk.Label(r1, text="CLAHE clipLimit:").pack(side="left")
        ttk.Scale(r1, from_=1, to=6, variable=self.clip_var, orient="horizontal", length=110,
                  command=lambda v: self.clip_label.config(text=f"{float(v):.1f}")).pack(side="left", padx=4)
        self.clip_label = ttk.Label(r1, text="2.0", width=4)
        self.clip_label.pack(side="left")

        r2 = ttk.Frame(settings)
        r2.pack(fill="x", pady=2)
        ttk.Checkbutton(r2, text="Hiện vùng phát hiện", variable=self.grid_var,
                        command=self.refresh_views).pack(side="left")
        ttk.Checkbutton(r2, text="Không tăng cường vùng nền phẳng", variable=self.skip_flat_var).pack(
            side="left", padx=12)
        ttk.Label(r2, text="Khung 1 hiển thị:").pack(side="left")
        view_cb = ttk.Combobox(r2, textvariable=self.view1_var, state="readonly", width=22,
                               values=list(VIEW1_OPTIONS.values()))
        view_cb.pack(side="left", padx=4)
        view_cb.bind("<<ComboboxSelected>>", lambda e: self.refresh_views())
        self.preset_desc = ttk.Label(r2, text=cc.PRESETS["default"]["description"], foreground="#666")
        self.preset_desc.pack(side="left", padx=14)

        status_bar = ttk.Frame(self.root)
        status_bar.pack(fill="x", padx=10)
        self.status = ttk.Label(status_bar, text="Hãy mở một ảnh để bắt đầu.", anchor="w")
        self.status.pack(side="left", fill="x", expand=True)
        self.verdict = tk.Label(status_bar, text="", font=("Segoe UI", 10, "bold"), fg="white", padx=8, pady=2)
        self.verdict.pack(side="right")

        self.image_frame = ttk.Frame(self.root, padding=(8, 4))
        self.image_frame.pack(fill="both", expand=True)
        self.canvases, self.panels = {}, {}
        specs = [("original", "ẢNH GỐC"),
                 ("global", "CÂN BẰNG HISTOGRAM TOÀN ẢNH (HE)"),
                 ("local", "TĂNG TƯƠNG PHẢN CỤC BỘ (CLAHE vùng thấp)")]
        for idx, (key, title) in enumerate(specs):
            panel = ttk.LabelFrame(self.image_frame, text=title, padding=4)
            panel.grid(row=0, column=idx, sticky="nsew", padx=4)
            self.image_frame.columnconfigure(idx, weight=1, uniform="img")
            canvas = tk.Canvas(panel, bg="#f3f3f3", highlightthickness=0, cursor="crosshair")
            canvas.pack(fill="both", expand=True)
            canvas.bind("<ButtonPress-1>", lambda e, k=key: self._on_press(k, e))
            canvas.bind("<B1-Motion>", lambda e, k=key: self._on_drag(k, e))
            canvas.bind("<ButtonRelease-1>", lambda e, k=key: self._on_release(k, e))
            canvas.bind("<Button-3>", lambda e: self.clear_roi())
            self.canvases[key], self.panels[key] = canvas, panel
        self.image_frame.rowconfigure(0, weight=1)
        self.image_frame.bind("<Configure>", self._on_resize)

        bottom = ttk.Frame(self.root, padding=8)
        bottom.pack(fill="both", expand=False)
        bottom.columnconfigure(0, weight=3)
        bottom.columnconfigure(1, weight=2)

        table_frame = ttk.LabelFrame(
            bottom, text="Kết quả từng vùng – chọn dòng hoặc nhấp vào ảnh; kéo chuột trên ảnh để chọn ROI, "
                         "chuột phải để xóa ROI", padding=6)
        table_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        columns = ("region", "mean", "std", "rms", "michelson", "entropy", "range", "status")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=8)
        headings = {"region": "Vùng", "mean": "Trung bình", "std": "Độ lệch chuẩn", "rms": "RMS",
                    "michelson": "Michelson", "entropy": "Entropy", "range": "P95−P5", "status": "Đánh giá"}
        widths = {"region": 70, "mean": 80, "std": 95, "rms": 60, "michelson": 75, "entropy": 70,
                  "range": 65, "status": 210}
        for col in columns:
            self.tree.heading(col, text=headings[col])
            self.tree.column(col, width=widths[col], anchor="center", stretch=(col == "status"))
        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        scrollbar.pack(side="right", fill="y")
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.bind("<<TreeviewSelect>>", self.on_tile_select)
        self.tree.tag_configure("low", foreground="#c62828")
        self.tree.tag_configure("normal", foreground="#237a3b")
        self.tree.tag_configure("roi", foreground="#8a6d00", background="#fff8dc")

        hist_frame = ttk.LabelFrame(bottom, text="Histogram vùng được chọn", padding=4)
        hist_frame.grid(row=0, column=1, sticky="nsew")
        self.fig = Figure(figsize=(5.0, 2.5), dpi=90)
        self.ax = self.fig.add_subplot(111)
        self.hist_canvas = FigureCanvasTkAgg(self.fig, master=hist_frame)
        self.hist_canvas.get_tk_widget().pack(fill="both", expand=True)
        self._clear_histogram()
        self._update_mode_widgets()

    # ------------------------------------------------------------------ thiết lập
    def _metric_key(self):
        return _key_of(cc.CRITERIA, self.metric_var.get(), "std")

    def _auto_key(self):
        return _key_of(cc.AUTO_MODES, self.auto_var.get(), "off")

    def _int(self, var, default, lo, hi):
        try:
            return max(lo, min(hi, int(var.get())))
        except (tk.TclError, ValueError):
            return default

    def current_settings(self) -> cc.Settings:
        return cc.Settings(
            mode=self.mode_var.get(),
            rows=self._int(self.rows_var, 3, 1, 12), cols=self._int(self.cols_var, 3, 1, 12),
            metric=self._metric_key(), thresholds=dict(self.thresholds), auto=self._auto_key(),
            window_frac=self._int(self.window_var, 10, 3, 40) / 100.0,
            clip_limit=float(self.clip_var.get()), skip_flat=self.skip_flat_var.get(),
            flat_range=self.flat_range,
            preset=_key_of({k: p["label"] for k, p in cc.PRESETS.items()}, self.preset_var.get(), "default"),
        )

    def apply_preset(self):
        key = _key_of({k: p["label"] for k, p in cc.PRESETS.items()}, self.preset_var.get(), "default")
        p = cc.PRESETS[key]
        self.mode_var.set(p["mode"])
        self.rows_var.set(p["rows"])
        self.cols_var.set(p["cols"])
        self.window_var.set(round(p["window_frac"] * 100))
        self.metric_var.set(cc.CRITERIA[p["metric"]])
        self.auto_var.set(cc.AUTO_MODES[p["auto"]])
        self.thresholds[p["metric"]] = p["threshold"]
        self.clip_var.set(p["clip_limit"])
        self.clip_label.config(text=f"{p['clip_limit']:.1f}")
        self.flat_range = p["flat_range"]
        self.preset_desc.config(text=p["description"])
        self._update_mode_widgets()
        self._on_metric_change()
        if self.original is not None:
            self.process_image()

    def _update_mode_widgets(self):
        grid = self.mode_var.get() == "grid"
        self.rows_spin.state(["!disabled"] if grid else ["disabled"])
        self.cols_spin.state(["!disabled"] if grid else ["disabled"])
        self.window_spin.state(["disabled"] if grid else ["!disabled"])

    def _on_metric_change(self):
        m = self._metric_key()
        if m != cc.COMBINED:
            _, _, lo, hi, _ = cc.METRICS[m]
            self.threshold_scale.configure(from_=lo, to=hi)
            self.threshold_var.set(self.thresholds[m])
        self._update_threshold_widgets()

    def _update_threshold_widgets(self):
        m = self._metric_key()
        manual = self._auto_key() == "off" and m != cc.COMBINED
        self.threshold_scale.state(["!disabled"] if manual else ["disabled"])
        if m == cc.COMBINED:
            txt = " / ".join(f"{self.thresholds[k]:.{DECIMALS[k]}f}" for k in cc.COMBINED_PARTS)
        else:
            txt = f"{self.thresholds[m]:.{DECIMALS[m]}f}"
        if self._auto_key() != "off":
            txt += " (tự động)"
        self.threshold_label.config(text=txt)

    def _on_threshold_move(self, value):
        m = self._metric_key()
        if m != cc.COMBINED:
            self.thresholds[m] = float(value)
            self._update_threshold_widgets()

    # ------------------------------------------------------------------ ảnh
    def open_image(self):
        path = filedialog.askopenfilename(
            title="Chọn ảnh",
            filetypes=[("Tệp ảnh", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"), ("Tất cả", "*.*")])
        if not path:
            return
        image = cc.imread_unicode(path)
        if image is None:
            messagebox.showerror("Lỗi", "Không thể đọc ảnh này.")
            return
        self.load_array(image, os.path.basename(path))

    def load_array(self, image, name="webcam.png"):
        self.original = image
        self.source_name = name
        self.result, self.roi, self.selected_id = None, None, None
        self._clear_table()
        self._clear_histogram()
        self.process_image()

    def process_image(self):
        if self.original is None:
            messagebox.showinfo("Thông báo", "Vui lòng mở ảnh trước.")
            return
        self.root.config(cursor="watch")
        self.root.update_idletasks()
        try:
            s = self.current_settings()
            self.result = cc.analyze(self.original, s)
        finally:
            self.root.config(cursor="")
        res = self.result
        # Ngưỡng tự động: cập nhật lại thanh trượt để người dùng thấy giá trị đã dùng
        self.thresholds.update(res.thresholds_used)
        self._on_metric_change()
        if self.roi is not None:
            r = self.roi
            self.roi = cc.make_roi(res.gray, r["x1"], r["y1"], r["x2"], r["y2"], res.settings)

        self.populate_table()
        sm = res.summary
        h, w = self.original.shape[:2]
        mode = f"lưới {s.rows}×{s.cols}" if s.mode == "grid" else f"cửa sổ trượt {res.window}px"
        self.status.config(
            text=f"{self.source_name} ({w}×{h}) | {mode} | {sm['n_regions']} vùng, {sm['n_low']} vùng thấp | "
                 f"Tối {sm['cause_pct']['dark']:.0f}% · Chói {sm['cause_pct']['bright']:.0f}% · "
                 f"Mờ {sm['cause_pct']['haze']:.0f}% · Nền phẳng {sm['cause_pct']['flat']:.0f}%")
        self.verdict.config(text=sm["verdict"], bg=LEVEL_COLORS[sm["level"]])

        items = self.tree.get_children()
        if items:
            first_low = next((r["id"] for r in res.regions if r["low"]), None)
            target = self.selected_id if self.selected_id in items else (first_low or items[0])
            self.tree.selection_set(target)
            self.tree.see(target)
        else:
            self.selected_id = None
            self._clear_histogram("Không phát hiện vùng tương phản thấp")
        self.refresh_views()

    def _clear_table(self):
        self.tree.delete(*self.tree.get_children())

    def _clear_histogram(self, message=None):
        self.ax.clear()
        self.ax.set_title(message or "Histogram mức xám", fontsize=9)
        self.ax.set_xlabel("Mức xám")
        self.ax.set_ylabel("Số pixel")
        self.fig.tight_layout()
        self.hist_canvas.draw_idle()

    def _all_rows(self):
        if self.result is None:
            return []
        return ([self.roi] if self.roi is not None else []) + list(self.result.regions)

    def populate_table(self):
        self._clear_table()
        for r in self._all_rows():
            m = r["metrics"]
            tag = "roi" if r["kind"] == "roi" else ("low" if r["low"] else "normal")
            self.tree.insert("", "end", iid=r["id"], tags=(tag,), values=(
                r["id"], f"{m['mean']:.1f}", f"{m['std']:.2f}", f"{m['rms']:.3f}", f"{m['michelson']:.2f}",
                f"{m['entropy']:.2f}", f"{m['range']:.0f}", reporting.status_text(r)))

    def on_tile_select(self, _event=None):
        sel = self.tree.selection()
        if not sel:
            return
        r = next((r for r in self._all_rows() if r["id"] == sel[0]), None)
        if r is None:
            return
        self.selected_id = r["id"]
        self.ax.clear()
        reporting.plot_histogram(self.ax, r)
        self.ax.set_xlabel("Mức xám (vùng xanh: P5–P95, nét đứt: trung bình)", fontsize=8)
        self.ax.set_ylabel("Số pixel", fontsize=8)
        self.fig.tight_layout()
        self.hist_canvas.draw_idle()
        self.refresh_views()

    # ------------------------------------------------------------------ hiển thị
    def _render(self, key):
        res = self.result
        if key == "original":
            if self.original is None:
                return None
            view = _key_of(VIEW1_OPTIONS, self.view1_var.get(), "original")
            base = self.original
            if res is not None and view == "overlay":
                base = cc.heat_overlay(self.original, res.heat)
            elif res is not None and view == "heat":
                base = cc.heat_image(res.heat)
        elif res is None:
            return None
        else:
            base = res.global_result if key == "global" else res.local_result
        if res is None:
            return base
        regions = res.regions if (self.grid_var.get() and key != "global") else []
        return cc.draw_regions(base, regions, self.selected_id, self.roi)

    def _show_image(self, key, image):
        canvas = self.canvases[key]
        canvas.delete("all")
        cw, ch = max(50, canvas.winfo_width()), max(50, canvas.winfo_height())
        if image is None:
            canvas.create_text(cw // 2, ch // 2, text="Chưa có ảnh" if key == "original" else "Chưa xử lý",
                               fill="#888")
            self.view_geom.pop(key, None)
            return
        h, w = image.shape[:2]
        scale = min(cw / w, ch / h)
        dw, dh = max(1, int(w * scale)), max(1, int(h * scale))
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        small = cv2.resize(image, (dw, dh), interpolation=interp)
        photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
        self.photo_refs[key] = photo
        ox, oy = (cw - dw) // 2, (ch - dh) // 2
        canvas.create_image(ox, oy, image=photo, anchor="nw")
        self.view_geom[key] = (scale, ox, oy, w, h)

    def refresh_views(self):
        titles = {"original": "ẢNH GỐC", "overlay": "ẢNH GỐC + HEATMAP (đỏ = tương phản thấp)",
                  "heat": "HEATMAP TƯƠNG PHẢN (đỏ = thấp, xanh = cao)"}
        self.panels["original"].config(text=titles[_key_of(VIEW1_OPTIONS, self.view1_var.get(), "original")])
        for key in ("original", "global", "local"):
            self._show_image(key, self._render(key))

    def _on_resize(self, _event):
        if self._resize_job:
            self.root.after_cancel(self._resize_job)
        self._resize_job = self.root.after(120, self.refresh_views)

    # ------------------------------------------------------------------ chuột trên ảnh
    def _to_image(self, key, x, y, clamp=True):
        g = self.view_geom.get(key)
        if g is None:
            return None
        scale, ox, oy, w, h = g
        ix, iy = (x - ox) / scale, (y - oy) / scale
        if not clamp and not (0 <= ix < w and 0 <= iy < h):
            return None
        return int(np.clip(ix, 0, w - 1)), int(np.clip(iy, 0, h - 1))

    def _on_press(self, key, e):
        if self.result is None or key not in self.view_geom:
            return
        self.drag = (key, e.x, e.y)

    def _on_drag(self, key, e):
        if not self.drag or self.drag[0] != key:
            return
        c = self.canvases[key]
        c.delete("rubber")
        c.create_rectangle(self.drag[1], self.drag[2], e.x, e.y, outline="#ffd000", width=2, dash=(4, 2),
                           tags="rubber")

    def _on_release(self, key, e):
        if not self.drag or self.drag[0] != key:
            return
        _, sx, sy = self.drag
        self.drag = None
        self.canvases[key].delete("rubber")
        if abs(e.x - sx) < 6 and abs(e.y - sy) < 6:  # nhấp chuột: chọn vùng
            p = self._to_image(key, e.x, e.y, clamp=False)
            if p is None:
                return
            if self.roi and self.roi["x1"] <= p[0] < self.roi["x2"] and self.roi["y1"] <= p[1] < self.roi["y2"]:
                target = self.roi
            else:
                target = cc.region_at(self.result.regions, *p)
            if target is None:
                self.status.config(text=f"Điểm ({p[0]}, {p[1]}) không thuộc vùng tương phản thấp nào.")
                return
            self.tree.selection_set(target["id"])
            self.tree.see(target["id"])
            return
        a, b = self._to_image(key, sx, sy), self._to_image(key, e.x, e.y)
        x1, x2 = sorted((a[0], b[0]))
        y1, y2 = sorted((a[1], b[1]))
        if x2 - x1 < 4 or y2 - y1 < 4:
            return
        self.roi = cc.make_roi(self.result.gray, x1, y1, x2 + 1, y2 + 1, self.result.settings)
        self.populate_table()
        self.tree.selection_set("ROI")
        self.tree.see("ROI")

    def clear_roi(self):
        if self.roi is None:
            return
        self.roi = None
        if self.selected_id == "ROI":
            self.selected_id = None
        self.populate_table()
        self.refresh_views()

    # ------------------------------------------------------------------ lưu / xuất
    def _need_result(self):
        if self.result is None:
            messagebox.showinfo("Thông báo", "Bạn cần mở ảnh và chạy phân tích trước.")
            return False
        return True

    def _stem(self):
        return os.path.splitext(self.source_name or "anh")[0]

    def save_local(self):
        if self._need_result():
            self._save_image(self.result.local_result, f"{self._stem()}_tang_tuong_phan_cuc_bo.png")

    def save_global(self):
        if self._need_result():
            self._save_image(self.result.global_result, f"{self._stem()}_can_bang_histogram.png")

    def save_heatmap(self):
        if self._need_result():
            img = cc.draw_regions(cc.heat_overlay(self.original, self.result.heat), self.result.regions,
                                  roi=self.roi, show_ok=False)
            self._save_image(img, f"{self._stem()}_heatmap.png")

    def _save_image(self, image, default_name):
        path = filedialog.asksaveasfilename(defaultextension=".png", initialfile=default_name,
                                            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if path:
            if cc.imwrite_unicode(path, image):
                messagebox.showinfo("Thành công", f"Đã lưu ảnh tại:\n{path}")
            else:
                messagebox.showerror("Lỗi", "Không thể lưu ảnh.")

    def export_pdf(self):
        if not self._need_result():
            return
        path = filedialog.asksaveasfilename(defaultextension=".pdf", initialfile=f"{self._stem()}_bao_cao.pdf",
                                            filetypes=[("PDF", "*.pdf")])
        if not path:
            return
        self.root.config(cursor="watch")
        self.root.update_idletasks()
        try:
            reporting.export_pdf(path, self.original, self.result, self.source_name, roi=self.roi)
        except Exception as ex:  # noqa: BLE001 – báo lỗi cho người dùng
            messagebox.showerror("Lỗi", f"Không xuất được PDF:\n{ex}")
            return
        finally:
            self.root.config(cursor="")
        if messagebox.askyesno("Thành công", f"Đã xuất báo cáo:\n{path}\n\nMở file ngay?"):
            os.startfile(path) if hasattr(os, "startfile") else None

    def open_batch(self):
        BatchDialog(self.root, self.current_settings())

    def open_webcam(self):
        if self.webcam is not None and self.webcam.winfo_exists():
            self.webcam.lift()
            return
        self.webcam = WebcamWindow(self.root, self.current_settings,
                                   lambda frame: self.load_array(frame, "webcam.png"))


class BatchDialog(tk.Toplevel):
    def __init__(self, master, settings: cc.Settings):
        super().__init__(master)
        self.title("Xử lý hàng loạt")
        self.geometry("640x300")
        self.resizable(False, False)
        self.transient(master)
        self.settings = settings
        self.queue = queue.Queue()
        self.cancel_flag = threading.Event()
        self.worker = None

        self.in_var, self.out_var = tk.StringVar(), tk.StringVar()
        self.pdf_var = tk.BooleanVar(value=False)
        f = ttk.Frame(self, padding=12)
        f.pack(fill="both", expand=True)
        f.columnconfigure(1, weight=1)
        ttk.Label(f, text="Thư mục ảnh:").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Entry(f, textvariable=self.in_var).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(f, text="Chọn…", command=self._pick_in).grid(row=0, column=2)
        ttk.Label(f, text="Thư mục kết quả:").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(f, textvariable=self.out_var).grid(row=1, column=1, sticky="ew", padx=6)
        ttk.Button(f, text="Chọn…", command=self._pick_out).grid(row=1, column=2)
        ttk.Checkbutton(f, text="Xuất thêm báo cáo PDF cho từng ảnh (chậm hơn)", variable=self.pdf_var).grid(
            row=2, column=0, columnspan=3, sticky="w", pady=4)
        preset = cc.PRESETS[settings.preset]["label"]
        ttk.Label(f, text=f"Dùng thiết lập hiện tại: {preset} • {cc.MODES[settings.mode]} • "
                          f"{cc.CRITERIA[settings.metric]} • {cc.AUTO_MODES[settings.auto]}",
                  foreground="#666", wraplength=600).grid(row=3, column=0, columnspan=3, sticky="w")
        self.progress = ttk.Progressbar(f, mode="determinate")
        self.progress.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(12, 4))
        self.log = ttk.Label(f, text="Kết quả gồm: ảnh tăng cường, ảnh heatmap, tong_hop.csv và "
                                     "chi_tiet_vung.csv (mở được bằng Excel).", wraplength=600)
        self.log.grid(row=5, column=0, columnspan=3, sticky="w")
        bf = ttk.Frame(f)
        bf.grid(row=6, column=0, columnspan=3, sticky="e", pady=(12, 0))
        self.start_btn = ttk.Button(bf, text="Bắt đầu", command=self.start)
        self.start_btn.pack(side="left", padx=4)
        self.close_btn = ttk.Button(bf, text="Đóng", command=self.close)
        self.close_btn.pack(side="left")
        self.protocol("WM_DELETE_WINDOW", self.close)

    def _pick_in(self):
        d = filedialog.askdirectory(parent=self, title="Chọn thư mục chứa ảnh")
        if d:
            self.in_var.set(d)
            if not self.out_var.get():
                self.out_var.set(os.path.join(d, "ket_qua"))

    def _pick_out(self):
        d = filedialog.askdirectory(parent=self, title="Chọn thư mục lưu kết quả")
        if d:
            self.out_var.set(d)

    def start(self):
        in_dir, out_dir = self.in_var.get().strip(), self.out_var.get().strip()
        if not os.path.isdir(in_dir):
            messagebox.showerror("Lỗi", "Thư mục ảnh không tồn tại.", parent=self)
            return
        if not reporting.list_images(in_dir):
            messagebox.showinfo("Thông báo", "Thư mục không có ảnh nào.", parent=self)
            return
        out_dir = out_dir or os.path.join(in_dir, "ket_qua")
        self.start_btn.state(["disabled"])
        self.close_btn.config(text="Dừng")
        self.cancel_flag.clear()

        def work():
            try:
                stats = reporting.run_batch(
                    in_dir, out_dir, self.settings, self.pdf_var.get(),
                    progress=lambda i, n, name: self.queue.put(("progress", i, n, name)),
                    cancelled=self.cancel_flag.is_set)
                self.queue.put(("done", stats, out_dir))
            except Exception as ex:  # noqa: BLE001
                self.queue.put(("error", str(ex)))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()
        self.after(100, self._poll)

    def _poll(self):
        try:
            while True:
                msg = self.queue.get_nowait()
                if msg[0] == "progress":
                    _, i, n, name = msg
                    self.progress.config(maximum=max(n, 1), value=i)
                    if name:
                        self.log.config(text=f"Đang xử lý {i + 1}/{n}: {name}")
                elif msg[0] == "done":
                    _, st, out_dir = msg
                    txt = f"Xong {st['done']}/{st['total']} ảnh. Kết quả tại: {out_dir}"
                    if st["errors"]:
                        txt += f"\nKhông đọc được: {', '.join(st['errors'])}"
                    if self.cancel_flag.is_set():
                        txt = "Đã dừng. " + txt
                    self.log.config(text=txt)
                    self._finish()
                    if hasattr(os, "startfile") and messagebox.askyesno(
                            "Hoàn tất", txt + "\n\nMở thư mục kết quả?", parent=self):
                        os.startfile(out_dir)
                    return
                elif msg[0] == "error":
                    self.log.config(text="Lỗi: " + msg[1])
                    self._finish()
                    return
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _finish(self):
        self.worker = None
        self.start_btn.state(["!disabled"])
        self.close_btn.config(text="Đóng")

    def close(self):
        if self.worker is not None:
            self.cancel_flag.set()
            return
        self.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = ContrastAnalyzerApp(root)
    root.mainloop()
