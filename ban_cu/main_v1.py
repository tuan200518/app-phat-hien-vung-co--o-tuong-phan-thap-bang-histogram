import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class ContrastAnalyzerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Phát hiện và cải thiện tương phản cục bộ")
        self.root.geometry("1450x900")
        self.root.minsize(1100, 720)

        self.original = None
        self.global_result = None
        self.local_result = None
        self.tiles = []
        self.selected_tile = None
        self.photo_refs = {}

        self.rows_var = tk.IntVar(value=3)
        self.cols_var = tk.IntVar(value=3)
        self.threshold_var = tk.DoubleVar(value=25.0)
        self.clip_var = tk.DoubleVar(value=2.0)
        self.grid_var = tk.BooleanVar(value=True)

        self._build_ui()

    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        top = ttk.Frame(self.root, padding=8)
        top.pack(fill="x")

        ttk.Button(top, text="📂 Mở ảnh", command=self.open_image).pack(side="left", padx=4)
        ttk.Button(top, text="Phân tích & xử lý", command=self.process_image).pack(side="left", padx=4)
        ttk.Button(top, text="Lưu ảnh cục bộ", command=self.save_local).pack(side="left", padx=4)
        ttk.Button(top, text="Lưu ảnh toàn cục", command=self.save_global).pack(side="left", padx=4)

        settings = ttk.LabelFrame(self.root, text="Thiết lập phân tích", padding=8)
        settings.pack(fill="x", padx=10, pady=(0, 8))
        ttk.Label(settings, text="Số hàng:").pack(side="left")
        ttk.Spinbox(settings, from_=1, to=12, width=5, textvariable=self.rows_var).pack(side="left", padx=(4, 12))
        ttk.Label(settings, text="Số cột:").pack(side="left")
        ttk.Spinbox(settings, from_=1, to=12, width=5, textvariable=self.cols_var).pack(side="left", padx=(4, 12))
        ttk.Label(settings, text="Ngưỡng độ lệch chuẩn:").pack(side="left")
        ttk.Scale(settings, from_=5, to=80, variable=self.threshold_var, orient="horizontal", length=180).pack(side="left", padx=5)
        self.threshold_label = ttk.Label(settings, text="25.0")
        self.threshold_label.pack(side="left", padx=(0, 12))
        self.threshold_var.trace_add("write", lambda *_: self.threshold_label.config(text=f"{self.threshold_var.get():.1f}"))
        ttk.Label(settings, text="CLAHE clipLimit:").pack(side="left")
        ttk.Scale(settings, from_=1, to=5, variable=self.clip_var, orient="horizontal", length=130).pack(side="left", padx=5)
        ttk.Checkbutton(settings, text="Hiện lưới vùng", variable=self.grid_var, command=self.refresh_views).pack(side="left", padx=12)

        self.status = ttk.Label(self.root, text="Hãy mở một ảnh để bắt đầu.", anchor="w", padding=(10, 4))
        self.status.pack(fill="x")

        image_frame = ttk.Frame(self.root, padding=(8, 4))
        image_frame.pack(fill="both", expand=True)
        self.image_panels = {}
        panel_specs = [
            ("original", "ẢNH GỐC"),
            ("global", "TĂNG TƯƠNG PHẢN TOÀN ẢNH"),
            ("local", "TĂNG TƯƠNG PHẢN CỤC BỘ"),
        ]
        for idx, (key, title) in enumerate(panel_specs):
            panel = ttk.LabelFrame(image_frame, text=title, padding=6)
            panel.grid(row=0, column=idx, sticky="nsew", padx=4)
            image_frame.columnconfigure(idx, weight=1)
            image_frame.rowconfigure(0, weight=1)
            label = ttk.Label(panel, text="Chưa có ảnh", anchor="center")
            label.pack(fill="both", expand=True)
            self.image_panels[key] = label

        bottom = ttk.Frame(self.root, padding=8)
        bottom.pack(fill="both", expand=False)
        bottom.columnconfigure(0, weight=3)
        bottom.columnconfigure(1, weight=2)

        table_frame = ttk.LabelFrame(bottom, text="Kết quả phân tích từng vùng (chọn một dòng để xem histogram)", padding=6)
        table_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        columns = ("region", "mean", "std", "range", "status")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=8)
        headings = {
            "region": "Vùng", "mean": "Trung bình", "std": "Độ lệch chuẩn",
            "range": "Dải sáng P95-P5", "status": "Đánh giá"
        }
        widths = {"region": 90, "mean": 100, "std": 120, "range": 130, "status": 150}
        for col in columns:
            self.tree.heading(col, text=headings[col])
            self.tree.column(col, width=widths[col], anchor="center")
        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        scrollbar.pack(side="right", fill="y")
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.bind("<<TreeviewSelect>>", self.on_tile_select)

        hist_frame = ttk.LabelFrame(bottom, text="Histogram vùng được chọn", padding=4)
        hist_frame.grid(row=0, column=1, sticky="nsew")
        self.fig = Figure(figsize=(5.0, 2.5), dpi=90)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_title("Histogram mức xám")
        self.ax.set_xlabel("Mức xám")
        self.ax.set_ylabel("Số pixel")
        self.fig.tight_layout()
        self.hist_canvas = FigureCanvasTkAgg(self.fig, master=hist_frame)
        self.hist_canvas.get_tk_widget().pack(fill="both", expand=True)

    def open_image(self):
        path = filedialog.askopenfilename(
            title="Chọn ảnh",
            filetypes=[("Tệp ảnh", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("Tất cả", "*.*")]
        )
        if not path:
            return
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            messagebox.showerror("Lỗi", "Không thể đọc ảnh này.")
            return
        self.original = image
        self.global_result = None
        self.local_result = None
        self.tiles = []
        self.selected_tile = None
        self.refresh_views()
        self.status.config(text=f"Đã mở: {os.path.basename(path)} | Kích thước: {image.shape[1]} × {image.shape[0]} px")
        self._clear_table()
        self._clear_histogram()

    def _clear_table(self):
        for item in self.tree.get_children():
            self.tree.delete(item)

    def _clear_histogram(self):
        self.ax.clear()
        self.ax.set_title("Histogram mức xám")
        self.ax.set_xlabel("Mức xám")
        self.ax.set_ylabel("Số pixel")
        self.hist_canvas.draw_idle()

    @staticmethod
    def to_gray(image):
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def analyze_tiles(self, gray, rows, cols, threshold):
        h, w = gray.shape
        result = []
        for r in range(rows):
            y1, y2 = round(r * h / rows), round((r + 1) * h / rows)
            for c in range(cols):
                x1, x2 = round(c * w / cols), round((c + 1) * w / cols)
                tile = gray[y1:y2, x1:x2]
                std = float(np.std(tile))
                mean = float(np.mean(tile))
                p5, p95 = np.percentile(tile, [5, 95])
                low = std < threshold
                result.append({
                    "id": f"R{r+1}-C{c+1}", "r": r, "c": c,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "mean": mean, "std": std, "range": float(p95-p5),
                    "low": low, "gray": tile.copy()
                })
        return result

    def process_image(self):
        if self.original is None:
            messagebox.showinfo("Thông báo", "Vui lòng mở ảnh trước.")
            return
        rows = max(1, min(12, int(self.rows_var.get())))
        cols = max(1, min(12, int(self.cols_var.get())))
        threshold = float(self.threshold_var.get())
        clip = float(self.clip_var.get())

        gray = self.to_gray(self.original)
        self.tiles = self.analyze_tiles(gray, rows, cols, threshold)

        # Tăng tương phản toàn ảnh bằng CLAHE trên kênh độ sáng LAB.
        lab = cv2.cvtColor(self.original, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
        global_l = clahe.apply(l)
        self.global_result = cv2.cvtColor(cv2.merge((global_l, a, b)), cv2.COLOR_LAB2BGR)

        # Tạo ảnh CLAHE ứng viên, sau đó chỉ trộn vào các vùng có tương phản thấp.
        enhanced_l = clahe.apply(l)
        mask = np.zeros(gray.shape, dtype=np.float32)
        for tile in self.tiles:
            if tile["low"]:
                mask[tile["y1"]:tile["y2"], tile["x1"]:tile["x2"]] = 1.0

        # Làm mềm ranh giới vùng để hạn chế đường nối đột ngột giữa các ô.
        feather = max(3, int(min(gray.shape) * 0.012))
        if feather % 2 == 0:
            feather += 1
        soft_mask = cv2.GaussianBlur(mask, (feather, feather), 0)
        soft_mask = np.clip(soft_mask, 0.0, 1.0)
        mixed_l = np.clip(
            l.astype(np.float32) * (1.0 - soft_mask) +
            enhanced_l.astype(np.float32) * soft_mask, 0, 255
        ).astype(np.uint8)
        self.local_result = cv2.cvtColor(cv2.merge((mixed_l, a, b)), cv2.COLOR_LAB2BGR)

        self.populate_table()
        self.refresh_views()
        low_count = sum(t["low"] for t in self.tiles)
        self.status.config(
            text=f"Phân tích hoàn tất: {len(self.tiles)} vùng | {low_count} vùng tương phản thấp | "
                 f"Ngưỡng độ lệch chuẩn: {threshold:.1f}"
        )
        if self.tiles:
            first = self.tree.get_children()[0]
            self.tree.selection_set(first)
            self.tree.focus(first)
            self.on_tile_select()

    def populate_table(self):
        self._clear_table()
        for tile in self.tiles:
            status = "Cần cải thiện" if tile["low"] else "Đạt"
            self.tree.insert(
                "", "end", iid=tile["id"],
                values=(tile["id"], f'{tile["mean"]:.2f}', f'{tile["std"]:.2f}',
                        f'{tile["range"]:.2f}', status),
                tags=("low" if tile["low"] else "normal",)
            )
        self.tree.tag_configure("low", foreground="#c62828")
        self.tree.tag_configure("normal", foreground="#237a3b")

    def on_tile_select(self, _event=None):
        selection = self.tree.selection()
        if not selection:
            return
        tile_id = selection[0]
        tile = next((t for t in self.tiles if t["id"] == tile_id), None)
        if tile is None:
            return
        self.selected_tile = tile
        self.ax.clear()
        hist = cv2.calcHist([tile["gray"]], [0], None, [256], [0, 256]).flatten()
        self.ax.plot(np.arange(256), hist, linewidth=1.2)
        self.ax.set_title(
            f'{tile["id"]} | mean={tile["mean"]:.1f}, std={tile["std"]:.1f} | '
            f'{"Tương phản thấp" if tile["low"] else "Đạt"}'
        )
        self.ax.set_xlabel("Mức xám")
        self.ax.set_ylabel("Số pixel")
        self.ax.set_xlim(0, 255)
        self.ax.grid(alpha=0.2)
        self.fig.tight_layout()
        self.hist_canvas.draw_idle()
        self.refresh_views()

    def draw_grid(self, image):
        if image is None or not self.grid_var.get() or not self.tiles:
            return image
        output = image.copy()
        for tile in self.tiles:
            color = (0, 0, 255) if tile["low"] else (0, 190, 0)
            thickness = 3 if self.selected_tile and tile["id"] == self.selected_tile["id"] else 1
            cv2.rectangle(output, (tile["x1"], tile["y1"]), (tile["x2"]-1, tile["y2"]-1), color, thickness)
            if tile["low"]:
                cv2.putText(output, "LOW", (tile["x1"]+5, tile["y1"]+22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        return output

    def _show_image(self, key, image):
        label = self.image_panels[key]
        if image is None:
            label.configure(image="", text="Chưa xử lý")
            return
        display = self.draw_grid(image) if key in ("original", "local") else image
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        panel = label.master
        panel.update_idletasks()
        max_w = max(280, panel.winfo_width() - 18)
        max_h = max(230, panel.winfo_height() - 35)
        pil.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(pil)
        self.photo_refs[key] = photo
        label.configure(image=photo, text="")

    def refresh_views(self):
        self._show_image("original", self.original)
        self._show_image("global", self.global_result)
        self._show_image("local", self.local_result)

    def save_local(self):
        self._save_image(self.local_result, "luu_anh_tang_tuong_phan_cuc_bo.png")

    def save_global(self):
        self._save_image(self.global_result, "luu_anh_tang_tuong_phan_toan_anh.png")

    def _save_image(self, image, default_name):
        if image is None:
            messagebox.showinfo("Thông báo", "Bạn cần mở ảnh và chạy phân tích trước.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png", initialfile=default_name,
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")]
        )
        if path:
            if cv2.imwrite(path, image):
                messagebox.showinfo("Thành công", f"Đã lưu ảnh tại:\n{path}")
            else:
                messagebox.showerror("Lỗi", "Không thể lưu ảnh.")


if __name__ == "__main__":
    root = tk.Tk()
    app = ContrastAnalyzerApp(root)
    root.mainloop()
