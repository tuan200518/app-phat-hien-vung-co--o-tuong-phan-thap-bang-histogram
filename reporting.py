"""Xuất báo cáo PDF và xử lý hàng loạt cả thư mục ảnh (xuất CSV mở được bằng Excel)."""

from __future__ import annotations

import csv
import os
from datetime import datetime

import cv2
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

import contrast_core as cc

A4 = (8.27, 11.69)


def _rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _thumb(img, max_side=1400):
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


def _threshold_text(res: cc.AnalysisResult) -> str:
    s = res.settings
    keys = cc.COMBINED_PARTS if s.metric == cc.COMBINED else (s.metric,)
    return ", ".join(f"{cc.METRICS[k][0]} < {res.thresholds_used[k]:.3g}" for k in keys)


def settings_lines(res: cc.AnalysisResult) -> list[str]:
    s = res.settings
    mode = cc.MODES[s.mode] + (f" ({s.rows}×{s.cols})" if s.mode == "grid" else f" (cửa sổ {res.window}px)")
    return [
        f"Ứng dụng: {cc.PRESETS[s.preset]['label']}",
        f"Chế độ: {mode}",
        f"Tiêu chí: {cc.CRITERIA[s.metric]}  |  {cc.AUTO_MODES[s.auto]}",
        f"Ngưỡng: {_threshold_text(res)}",
        f"CLAHE clipLimit: {s.clip_limit:.1f}  |  Bỏ qua nền phẳng: {'có' if s.skip_flat else 'không'}",
    ]


def export_pdf(path: str, image: np.ndarray, res: cc.AnalysisResult, source_name: str = "", roi=None):
    with PdfPages(path) as pdf:
        for fig in build_report_pages(image, res, source_name, roi):
            pdf.savefig(fig)


def build_report_pages(image: np.ndarray, res: cc.AnalysisResult, source_name: str = "", roi=None) -> list:
    """Dựng các trang báo cáo (Figure khổ A4) – dùng chung cho PDF và xem trước."""
    sm = res.summary
    pages = []
    # ---------- Trang 1: tổng quan ----------
    fig = Figure(figsize=A4)
    fig.text(0.5, 0.965, "BÁO CÁO PHÁT HIỆN VÙNG TƯƠNG PHẢN THẤP", ha="center", fontsize=15, weight="bold")
    fig.text(0.5, 0.945, f"{source_name}  •  {image.shape[1]}×{image.shape[0]} px  •  "
                         f"{datetime.now():%d/%m/%Y %H:%M}", ha="center", fontsize=9, color="#555")
    color = {"good": "#1b7a3a", "warn": "#b26a00", "bad": "#c62828"}[sm["level"]]
    fig.text(0.07, 0.915, "Kết luận: " + sm["verdict"], fontsize=11, weight="bold", color=color)
    y = 0.89
    for line in settings_lines(res):
        fig.text(0.07, y, line, fontsize=9)
        y -= 0.018
    causes = "  |  ".join(f"{cc.CAUSES[k]}: {v:.1f}%" for k, v in sm["cause_pct"].items())
    fig.text(0.07, y, "Tỉ lệ diện tích vùng thấp theo nguyên nhân:", fontsize=8, color="#333")
    fig.text(0.09, y - 0.016, causes, fontsize=8, color="#333")

    g = cc.compute_metrics(res.gray)
    fig.text(0.07, y - 0.034,
             f"Toàn ảnh: TB={g['mean']:.1f}, std={g['std']:.1f}, entropy={g['entropy']:.2f} bit, "
             f"P95−P5={g['range']:.0f}, Michelson={g['michelson']:.2f}", fontsize=8, color="#333")
    y -= 0.02

    panels = [
        ("Ảnh gốc + vùng phát hiện", _rgb(_thumb(cc.draw_regions(image, res.regions, roi=roi)))),
        ("Heatmap tương phản (đỏ = thấp)", None),
        ("Cân bằng histogram toàn ảnh (HE)", _rgb(_thumb(res.global_result))),
        ("Tăng tương phản cục bộ (CLAHE vùng thấp)", _rgb(_thumb(res.local_result))),
    ]
    top = y - 0.05
    for i, (title, img) in enumerate(panels):
        r, c = divmod(i, 2)
        ax = fig.add_axes([0.05 + c * 0.465, top - (r + 1) * 0.36 + 0.02, 0.43, 0.32])
        if img is None:
            im = ax.imshow(_rgb(_thumb(image)), alpha=1.0)
            im = ax.imshow(_thumb(res.heat), cmap="jet", alpha=0.5, vmin=0, vmax=255)
            cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.01, ticks=[0, 127, 255])
            cb.ax.set_yticklabels(["cao", "ngưỡng", "thấp"], fontsize=7)
        else:
            ax.imshow(img)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    pages.append(fig)

    # ---------- Trang 2: bảng vùng + histogram ----------
    rows = ([roi] if roi is not None else []) + list(res.regions)
    fig = Figure(figsize=A4)
    fig.text(0.5, 0.965, "CHI TIẾT TỪNG VÙNG", ha="center", fontsize=13, weight="bold")
    header = ["Vùng", "TB", "Std", "RMS", "Michelson", "Entropy", "P95−P5", "Đánh giá"]
    shown = rows[:40]
    table_h = 0.018 * (len(shown) + 1)
    if shown:
        ax = fig.add_axes([0.04, 0.94 - table_h, 0.92, table_h])
        ax.axis("off")
        cells = [[r["id"], f"{r['metrics']['mean']:.1f}", f"{r['metrics']['std']:.1f}",
                  f"{r['metrics']['rms']:.3f}", f"{r['metrics']['michelson']:.2f}",
                  f"{r['metrics']['entropy']:.2f}", f"{r['metrics']['range']:.0f}", status_text(r)]
                 for r in shown]
        tb = ax.table(cellText=cells, colLabels=header, bbox=[0, 0, 1, 1], cellLoc="center",
                      colWidths=[0.08, 0.08, 0.08, 0.08, 0.1, 0.09, 0.09, 0.3])
        tb.auto_set_font_size(False)
        tb.set_fontsize(7)
        for (ri, _), cell in tb.get_celld().items():
            if ri == 0:
                cell.set_facecolor("#e8e8e8")
            elif shown[ri - 1].get("low"):
                cell.get_text().set_color("#c62828")
    else:
        fig.text(0.5, 0.9, "Không phát hiện vùng tương phản thấp.", ha="center", fontsize=10)
    if len(rows) > len(shown):
        fig.text(0.05, 0.93 - table_h, f"(… và {len(rows) - len(shown)} vùng khác)", fontsize=7)

    hist_rows = (([roi] if roi is not None else []) + [r for r in res.regions if r["low"]])[:6]
    hist_top = 0.94 - table_h - 0.06
    if hist_rows and hist_top < 0.5:  # bảng dài: chuyển histogram sang trang mới
        pages.append(fig)
        fig = Figure(figsize=A4)
        fig.text(0.5, 0.965, "HISTOGRAM CÁC VÙNG", ha="center", fontsize=13, weight="bold")
        hist_top = 0.92
    for i, r in enumerate(hist_rows):
        rr, c = divmod(i, 2)
        ax = fig.add_axes([0.08 + c * 0.47, hist_top - (rr + 1) * 0.15 + 0.03, 0.39, 0.11])
        plot_histogram(ax, r, small=True)
    pages.append(fig)
    return pages


def status_text(r: dict) -> str:
    if r["kind"] == "roi":
        return "Vùng chọn tay" + (f" – {cc.CAUSES[r['cause']]}" if r["low"] else " – Đạt")
    return f"Thấp – {cc.CAUSES[r['cause']]}" if r["low"] else "Đạt"


def plot_histogram(ax, r: dict, small: bool = False):
    hist = np.bincount(r["pixels"], minlength=256)
    m = r["metrics"]
    color = "#c62828" if r["low"] else "#2e7d32"
    if r["kind"] == "roi":
        color = "#b8860b"
    ax.fill_between(np.arange(256), hist, color=color, alpha=0.35, step="mid")
    ax.plot(np.arange(256), hist, color=color, linewidth=0.9)
    ax.axvspan(m["p5"], m["p95"], color="#1565c0", alpha=0.08)
    ax.axvline(m["mean"], color="#333", linestyle="--", linewidth=0.8)
    ax.set_xlim(0, 255)
    fs = 7 if small else 9
    ax.set_title(f"{r['id']} | TB={m['mean']:.0f} std={m['std']:.1f} H={m['entropy']:.2f} "
                 f"P95−P5={m['range']:.0f}", fontsize=fs)
    ax.tick_params(labelsize=fs - 1)
    ax.grid(alpha=0.2)


# ---------------------------------------------------------------------------
# Xử lý hàng loạt
# ---------------------------------------------------------------------------
SUMMARY_HEADER = ["Tệp", "Rộng", "Cao", "Ứng dụng", "Chế độ", "Tiêu chí", "Ngưỡng", "Số vùng",
                  "Số vùng thấp", "% diện tích thấp", "% thấp (trừ nền phẳng)",
                  "% thiếu sáng", "% dư sáng", "% mờ/sương", "% nền phẳng",
                  "Std toàn ảnh", "Entropy toàn ảnh", "Đánh giá", "Mức"]
DETAIL_HEADER = ["Tệp", "Vùng", "x1", "y1", "x2", "y2", "Diện tích (px)", "TB", "Std", "RMS",
                 "Michelson", "Entropy", "P5", "P95", "P95−P5", "Đánh giá"]


def list_images(folder: str) -> list[str]:
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith(cc.IMAGE_EXTS) and os.path.isfile(os.path.join(folder, f)))


def run_batch(in_dir: str, out_dir: str, settings: cc.Settings, export_pdfs: bool = False,
              progress=None, cancelled=lambda: False) -> dict:
    """progress(i, n, tên_tệp) được gọi trước mỗi ảnh. Trả về thống kê."""
    files = list_images(in_dir)
    os.makedirs(out_dir, exist_ok=True)
    errors, done = [], 0
    sum_path = os.path.join(out_dir, "tong_hop.csv")
    det_path = os.path.join(out_dir, "chi_tiet_vung.csv")
    with open(sum_path, "w", newline="", encoding="utf-8-sig") as fs, \
         open(det_path, "w", newline="", encoding="utf-8-sig") as fd:
        ws, wd = csv.writer(fs), csv.writer(fd)
        ws.writerow(SUMMARY_HEADER)
        wd.writerow(DETAIL_HEADER)
        for i, path in enumerate(files):
            if cancelled():
                break
            name = os.path.basename(path)
            if progress:
                progress(i, len(files), name)
            img = cc.imread_unicode(path)
            if img is None:
                errors.append(name)
                continue
            res = cc.analyze(img, settings)
            stem = os.path.splitext(name)[0]
            cc.imwrite_unicode(os.path.join(out_dir, f"{stem}_cuc_bo.png"), res.local_result)
            cc.imwrite_unicode(os.path.join(out_dir, f"{stem}_heatmap.png"),
                               cc.draw_regions(cc.heat_overlay(img, res.heat), res.regions, show_ok=False))
            if export_pdfs:
                export_pdf(os.path.join(out_dir, f"{stem}_bao_cao.pdf"), img, res, name)
            sm, s = res.summary, res.settings
            g = cc.compute_metrics(res.gray)
            cp = sm["cause_pct"]
            ws.writerow([name, img.shape[1], img.shape[0], cc.PRESETS[s.preset]["label"], cc.MODES[s.mode],
                         cc.CRITERIA[s.metric], _threshold_text(res), sm["n_regions"], sm["n_low"],
                         f"{sm['low_pct']:.2f}", f"{sm['low_pct_excl_flat']:.2f}", f"{cp['dark']:.2f}",
                         f"{cp['bright']:.2f}", f"{cp['haze']:.2f}", f"{cp['flat']:.2f}",
                         f"{g['std']:.2f}", f"{g['entropy']:.3f}", sm["verdict"], sm["level"]])
            for r in res.regions:
                m = r["metrics"]
                wd.writerow([name, r["id"], r["x1"], r["y1"], r["x2"], r["y2"], r["area"],
                             f"{m['mean']:.2f}", f"{m['std']:.2f}", f"{m['rms']:.4f}", f"{m['michelson']:.3f}",
                             f"{m['entropy']:.3f}", int(m["p5"]), int(m["p95"]), int(m["range"]), status_text(r)])
            done += 1
    if progress:
        progress(len(files), len(files), "")
    return {"total": len(files), "done": done, "errors": errors, "summary_csv": sum_path, "detail_csv": det_path}
