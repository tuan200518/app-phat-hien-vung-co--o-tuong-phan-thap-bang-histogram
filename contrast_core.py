"""Lõi xử lý: đo tương phản bằng histogram, phát hiện vùng tương phản thấp và tăng cường.

Mọi chỉ số đều được tính trực tiếp từ histogram mức xám (256 bin) của vùng ảnh,
nên cùng một hàm dùng được cho cả ô lưới, cửa sổ trượt, vùng chọn tay (ROI) và webcam.
Module này không phụ thuộc giao diện để có thể dùng lại khi xử lý hàng loạt.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# ---------------------------------------------------------------------------
# Định nghĩa chỉ số
# ---------------------------------------------------------------------------
# key: (nhãn hiển thị, ngưỡng mặc định, min thanh trượt, max thanh trượt, trần cho ngưỡng tự động)
METRICS = {
    "std": ("Độ lệch chuẩn", 25.0, 2.0, 80.0, 40.0),
    "rms": ("RMS contrast", 0.10, 0.01, 0.30, 0.16),
    "michelson": ("Michelson (P5–P95)", 0.30, 0.02, 1.00, 0.60),
    "entropy": ("Entropy histogram (bit)", 5.0, 1.0, 8.0, 6.5),
    "range": ("Dải sáng P95−P5", 60.0, 5.0, 200.0, 120.0),
}
COMBINED = "combined"
COMBINED_LABEL = "Kết hợp (≥2/3: std, entropy, dải sáng)"
COMBINED_PARTS = ("std", "entropy", "range")

CRITERIA = {**{k: v[0] for k, v in METRICS.items()}, COMBINED: COMBINED_LABEL}
DEFAULT_THRESHOLDS = {k: v[1] for k, v in METRICS.items()}

AUTO_MODES = {
    "off": "Thủ công",
    "otsu": "Tự động – Otsu",
    "mean_std": "Tự động – TB − 1σ",
}

MODES = {"grid": "Lưới ô cố định", "sliding": "Cửa sổ trượt (heatmap)"}

# Nguyên nhân của vùng tương phản thấp
CAUSES = {
    "flat": "Nền phẳng (đồng màu)",
    "dark": "Thiếu sáng (tối)",
    "bright": "Dư sáng / nhạt màu",
    "haze": "Mờ / sương (dải xám hẹp)",
}
DARK_MEAN = 70.0
BRIGHT_MEAN = 185.0

# ---------------------------------------------------------------------------
# Ứng dụng thực tế (preset tham số)
# ---------------------------------------------------------------------------
PRESETS = {
    "default": {
        "label": "Mặc định (ảnh thường)",
        "mode": "grid", "rows": 3, "cols": 3, "metric": "std", "threshold": 25.0,
        "auto": "off", "window_frac": 0.10, "clip_limit": 2.0, "flat_range": 8.0,
        "description": "Chia lưới 3×3, ngưỡng độ lệch chuẩn 25 – giống phiên bản gốc.",
    },
    "xray": {
        "label": "Ảnh y tế (X-quang)",
        "mode": "sliding", "rows": 4, "cols": 4, "metric": "std", "threshold": 14.0,
        "auto": "off", "window_frac": 0.06, "clip_limit": 3.0, "flat_range": 10.0,
        "description": "Cửa sổ nhỏ để bắt các vùng mô mềm mờ; nền đen ngoài phim được bỏ qua.",
    },
    "document": {
        "label": "Tài liệu trước OCR",
        "mode": "sliding", "rows": 6, "cols": 4, "metric": "range", "threshold": 70.0,
        "auto": "off", "window_frac": 0.05, "clip_limit": 2.5, "flat_range": 15.0,
        "description": "Đo dải sáng P95−P5 quanh dòng chữ; chữ bị nhạt sẽ có dải hẹp.",
    },
    "night": {
        "label": "Camera đêm / giám sát",
        "mode": "sliding", "rows": 4, "cols": 4, "metric": "std", "threshold": 20.0,
        "auto": "otsu", "window_frac": 0.08, "clip_limit": 3.5, "flat_range": 5.0,
        "description": "Ngưỡng Otsu tự động; cảnh báo khi phần lớn khung hình thiếu sáng.",
    },
}


@dataclass
class Settings:
    mode: str = "grid"
    rows: int = 3
    cols: int = 3
    metric: str = "std"
    thresholds: dict = field(default_factory=lambda: dict(DEFAULT_THRESHOLDS))
    auto: str = "off"
    window_frac: float = 0.10      # cạnh cửa sổ trượt so với cạnh ngắn của ảnh
    clip_limit: float = 2.0
    skip_flat: bool = True         # không tăng cường vùng nền phẳng (tránh khuếch đại nhiễu)
    flat_range: float = 8.0        # P95−P5 nhỏ hơn giá trị này coi là nền phẳng
    min_area_frac: float = 0.004   # vùng nhỏ hơn 0,4% diện tích ảnh bị bỏ qua (chế độ trượt)
    preset: str = "default"

    @classmethod
    def from_preset(cls, key: str, base: "Settings | None" = None) -> "Settings":
        p = PRESETS[key]
        s = replace(base) if base else cls()
        s.thresholds = dict(s.thresholds)
        s.mode, s.rows, s.cols = p["mode"], p["rows"], p["cols"]
        s.metric, s.auto = p["metric"], p["auto"]
        s.thresholds[p["metric"]] = p["threshold"]
        s.window_frac, s.clip_limit, s.flat_range = p["window_frac"], p["clip_limit"], p["flat_range"]
        s.preset = key
        return s


@dataclass
class AnalysisResult:
    settings: Settings
    gray: np.ndarray
    regions: list
    thresholds_used: dict
    heat: np.ndarray            # uint8, kích thước ảnh gốc; 255 = tương phản rất thấp
    low_mask: np.ndarray        # uint8 0/1 – toàn bộ vùng bị đánh giá thấp
    enhance_mask: np.ndarray    # uint8 0/1 – phần thực sự được tăng cường
    global_result: np.ndarray | None
    local_result: np.ndarray | None
    summary: dict
    window: int = 0             # cạnh cửa sổ trượt (px ảnh gốc)


# ---------------------------------------------------------------------------
# Đọc / ghi ảnh hỗ trợ đường dẫn Unicode (tiếng Việt) trên Windows
# ---------------------------------------------------------------------------
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def imread_unicode(path: str) -> np.ndarray | None:
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.dtype != np.uint8:
        # Ảnh 16-bit / số thực (thường gặp ở ảnh y tế): chuẩn hóa tuyến tính về 0..255
        img = img.astype(np.float32)
        lo, hi = float(img.min()), float(img.max())
        img = ((img - lo) * (255.0 / (hi - lo)) if hi > lo else img * 0).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def imwrite_unicode(path: str, image: np.ndarray) -> bool:
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        return False
    try:
        buf.tofile(path)
    except OSError:
        return False
    return True


# ---------------------------------------------------------------------------
# Chỉ số tương phản từ histogram
# ---------------------------------------------------------------------------
_LEVELS = np.arange(256, dtype=np.float64)


def metrics_from_hist(hist: np.ndarray) -> dict:
    """Tính các chỉ số từ histogram 256 bin; hỗ trợ histogram dạng lô (..., 256)."""
    hist = np.asarray(hist, dtype=np.float64)
    n = hist.sum(axis=-1)
    safe_n = np.where(n > 0, n, 1.0)
    mean = (hist * _LEVELS).sum(axis=-1) / safe_n
    ex2 = (hist * _LEVELS ** 2).sum(axis=-1) / safe_n
    std = np.sqrt(np.maximum(ex2 - mean ** 2, 0.0))
    cdf = np.cumsum(hist, axis=-1)
    p5 = (cdf < 0.05 * n[..., None]).sum(axis=-1).astype(np.float64)
    p95 = (cdf < 0.95 * n[..., None]).sum(axis=-1).astype(np.float64)
    rng = p95 - p5
    michelson = np.where(p95 + p5 > 0, rng / np.maximum(p95 + p5, 1e-9), 0.0)
    prob = hist / safe_n[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(prob > 0, prob * np.log2(prob), 0.0).sum(axis=-1)
    return {
        "mean": mean, "std": std, "rms": std / 255.0, "p5": p5, "p95": p95,
        "range": rng, "michelson": michelson, "entropy": ent,
    }


def compute_metrics(pixels: np.ndarray) -> dict:
    pixels = np.asarray(pixels, dtype=np.uint8).ravel()
    hist = np.bincount(pixels, minlength=256)
    return {k: float(v) for k, v in metrics_from_hist(hist).items()}


def window_metric_maps(gray: np.ndarray, win: int, stride: int) -> dict:
    """Chỉ số của mọi cửa sổ win×win, bước trượt `stride` – mỗi cửa sổ có histogram riêng."""
    views = sliding_window_view(gray, (win, win))[::stride, ::stride]
    ny, nx = views.shape[:2]
    hists = np.empty((ny, nx, 256), dtype=np.int32)
    offsets = (np.arange(nx, dtype=np.int64) * 256)[:, None]
    for i in range(ny):
        block = views[i].reshape(nx, -1).astype(np.int64) + offsets
        hists[i] = np.bincount(block.ravel(), minlength=nx * 256).reshape(nx, 256)
    return metrics_from_hist(hists)


def _upsample_map(m: np.ndarray, stride: int, win: int, shape: tuple) -> np.ndarray:
    """Đưa bản đồ (ny, nx) về kích thước ảnh, căn giữa theo tâm cửa sổ."""
    H, W = shape
    ny, nx = m.shape
    th, tw = (ny - 1) * stride + 1, (nx - 1) * stride + 1
    up = cv2.resize(m.astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR)
    top, left = win // 2, win // 2
    bottom, right = max(0, H - top - th), max(0, W - left - tw)
    return cv2.copyMakeBorder(up, top, bottom, left, right, cv2.BORDER_REPLICATE)[:H, :W]


# ---------------------------------------------------------------------------
# Ngưỡng tự động
# ---------------------------------------------------------------------------
def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-9:
        return hi
    hist, edges = np.histogram(v, bins=bins, range=(lo, hi))
    p = hist / hist.sum()
    centers = (edges[:-1] + edges[1:]) / 2
    omega = np.cumsum(p)
    mu = np.cumsum(p * centers)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu[-1] * omega - mu) ** 2 / (omega * (1 - omega))
    sigma_b = np.nan_to_num(sigma_b[:-1], nan=-1, posinf=-1)
    return float(edges[int(np.argmax(sigma_b)) + 1])


def auto_threshold(values: np.ndarray, metric: str, method: str) -> float:
    _, _, lo, hi, cap = METRICS[metric]
    v = np.asarray(values, dtype=np.float64).ravel()
    if method == "otsu":
        thr = otsu_threshold(v)
    else:  # mean_std
        thr = float(v.mean() - v.std())
    # Giới hạn trần: ảnh vốn tương phản tốt không bị Otsu "ép" chia đôi.
    return float(np.clip(thr, lo, min(cap, hi)))


# ---------------------------------------------------------------------------
# Phân loại
# ---------------------------------------------------------------------------
def classify_cause(m: dict, flat_range: float) -> str:
    if m["range"] < flat_range:
        return "flat"
    if m["mean"] < DARK_MEAN:
        return "dark"
    if m["mean"] > BRIGHT_MEAN:
        return "bright"
    return "haze"


def cause_map_from(maps: dict, flat_range: float) -> np.ndarray:
    """Chỉ số nguyên nhân (theo thứ tự CAUSES) cho từng pixel, cùng quy tắc với classify_cause."""
    flat = maps["range"] < flat_range
    dark = ~flat & (maps["mean"] < DARK_MEAN)
    bright = ~flat & ~dark & (maps["mean"] > BRIGHT_MEAN)
    out = np.full(maps["mean"].shape, list(CAUSES).index("haze"), np.uint8)
    out[flat] = list(CAUSES).index("flat")
    out[dark] = list(CAUSES).index("dark")
    out[bright] = list(CAUSES).index("bright")
    return out


def is_low(m: dict, metric: str, thresholds: dict):
    """Trả về mảng/bool: True nếu tương phản thấp theo tiêu chí đang chọn."""
    if metric == COMBINED:
        votes = sum((np.asarray(m[k]) < thresholds[k]).astype(np.int32) for k in COMBINED_PARTS)
        return votes >= 2
    return np.asarray(m[metric]) < thresholds[metric]


def heat_from_maps(maps: dict, metric: str, thresholds: dict) -> np.ndarray:
    """0..1: 0.5 tại ngưỡng, 1 = tương phản cực thấp."""
    if metric == COMBINED:
        parts = [np.clip(1 - maps[k] / (2 * thresholds[k]), 0, 1) for k in COMBINED_PARTS]
        return np.mean(parts, axis=0)
    return np.clip(1 - maps[metric] / (2 * max(thresholds[metric], 1e-9)), 0, 1)


# ---------------------------------------------------------------------------
# Pipeline chính
# ---------------------------------------------------------------------------
def _odd(n: int) -> int:
    n = int(round(n))
    return n if n % 2 == 1 else n + 1


def _make_region(gray, rid, kind, x1, y1, x2, y2, s: Settings, mask_crop=None, contour=None, low=None):
    crop = gray[y1:y2, x1:x2]
    pixels = crop[mask_crop] if mask_crop is not None else crop.ravel()
    m = compute_metrics(pixels)
    if low is None:
        low = bool(is_low(m, s.metric, s.thresholds))
    cause = classify_cause(m, s.flat_range) if low else None
    return {
        "id": rid, "kind": kind, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        "metrics": m, "low": low, "cause": cause, "area": int(pixels.size),
        "pixels": pixels, "mask_crop": mask_crop, "contour": contour,
    }


def region_at(regions: list, x: int, y: int):
    """Vùng chứa điểm (x, y) – ưu tiên vùng có diện tích nhỏ nhất."""
    hits = []
    for r in regions:
        if r["x1"] <= x < r["x2"] and r["y1"] <= y < r["y2"]:
            mc = r["mask_crop"]
            if mc is None or mc[y - r["y1"], x - r["x1"]]:
                hits.append(r)
    return min(hits, key=lambda r: r["area"]) if hits else None


def make_roi(gray: np.ndarray, x1, y1, x2, y2, s: Settings) -> dict:
    return _make_region(gray, "ROI", "roi", x1, y1, x2, y2, s)


def analyze(image: np.ndarray, s: Settings, work_max_side: int = 1024, enhance: bool = True,
            max_regions: int = 60) -> AnalysisResult:
    s = replace(s, thresholds=dict(s.thresholds))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape

    # 1) Bản đồ chỉ số bằng cửa sổ trượt (tính trên ảnh thu nhỏ để nhanh)
    scale = min(1.0, work_max_side / max(H, W))
    work = cv2.resize(gray, (max(1, round(W * scale)), max(1, round(H * scale))),
                      interpolation=cv2.INTER_AREA) if scale < 1 else gray
    wh, ww = work.shape
    win = min(_odd(max(9, s.window_frac * min(wh, ww))), min(wh, ww))
    stride = max(1, win // 4)
    small = window_metric_maps(work, win, stride)
    maps = {k: _upsample_map(v, stride, win, (wh, ww)) for k, v in small.items()}

    # 2) Danh sách vùng
    metric_keys = COMBINED_PARTS if s.metric == COMBINED else (s.metric,)
    if s.mode == "grid":
        rows, cols = max(1, int(s.rows)), max(1, int(s.cols))
        boxes = []
        for r in range(rows):
            y1, y2 = round(r * H / rows), round((r + 1) * H / rows)
            for c in range(cols):
                x1, x2 = round(c * W / cols), round((c + 1) * W / cols)
                boxes.append((f"R{r + 1}-C{c + 1}", x1, y1, x2, y2))
        if s.auto != "off":
            tile_m = [compute_metrics(gray[y1:y2, x1:x2]) for _, x1, y1, x2, y2 in boxes]
            for k in metric_keys:
                s.thresholds[k] = auto_threshold([m[k] for m in tile_m], k, s.auto)
        regions = [_make_region(gray, rid, "tile", x1, y1, x2, y2, s) for rid, x1, y1, x2, y2 in boxes]
        low_mask = np.zeros((H, W), np.uint8)
        for rg in regions:
            if rg["low"]:
                low_mask[rg["y1"]:rg["y2"], rg["x1"]:rg["x2"]] = 1
    else:
        if s.auto != "off":
            for k in metric_keys:
                s.thresholds[k] = auto_threshold(maps[k], k, s.auto)
        low_px = is_low(maps, s.metric, s.thresholds).astype(np.uint8)
        k = _odd(max(3, win // 2))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        low_px = cv2.morphologyEx(low_px, cv2.MORPH_OPEN, kernel)
        low_px = cv2.morphologyEx(low_px, cv2.MORPH_CLOSE, kernel)

        # Nguyên nhân xác định theo từng pixel (từ histogram cửa sổ quanh pixel đó),
        # sau đó tách vùng liên thông riêng cho từng nguyên nhân.
        cause_map = cause_map_from(maps, s.flat_range)
        small_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(max(3, win // 4)),) * 2)
        min_area = s.min_area_frac * wh * ww
        comps = []
        for ci, cause in enumerate(CAUSES):
            part = cv2.morphologyEx(((cause_map == ci) & (low_px > 0)).astype(np.uint8), cv2.MORPH_OPEN, small_k)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(part, connectivity=8)
            comps += [(stats[i, cv2.CC_STAT_AREA], cause, labels, i, stats[i, :4])
                      for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
        comps.sort(key=lambda c: -c[0])
        comps = comps[:max_regions]
        inv = 1.0 / scale
        regions = []
        kept = np.zeros_like(low_px)
        for _, cause, labels, i, (x, y, w, h) in comps:
            comp = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
            kept[y:y + h, x:x + w] |= comp
            X1, Y1 = int(x * inv), int(y * inv)
            X2, Y2 = min(W, int(np.ceil((x + w) * inv))), min(H, int(np.ceil((y + h) * inv)))
            mask_crop = cv2.resize(comp, (X2 - X1, Y2 - Y1), interpolation=cv2.INTER_NEAREST).astype(bool)
            if not mask_crop.any():
                continue
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contour = [((c.astype(np.float32) + [x, y]) * inv).astype(np.int32) for c in cnts]
            rg = _make_region(gray, f"V{len(regions) + 1}", "region", X1, Y1, X2, Y2, s,
                              mask_crop=mask_crop, contour=contour, low=True)
            rg["cause"] = cause
            regions.append(rg)
        low_mask = cv2.resize(kept, (W, H), interpolation=cv2.INTER_NEAREST) if scale < 1 else kept

    # 3) Heatmap hiển thị
    heat_small = heat_from_maps(maps, s.metric, s.thresholds)
    heat = cv2.resize((heat_small * 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)

    # 4) Mặt nạ tăng cường (bỏ nền phẳng nếu được chọn)
    enhance_mask = np.zeros((H, W), np.uint8)
    for rg in regions:
        if not rg["low"] or (s.skip_flat and rg["cause"] == "flat"):
            continue
        sl = (slice(rg["y1"], rg["y2"]), slice(rg["x1"], rg["x2"]))
        enhance_mask[sl] = 1 if rg["mask_crop"] is None else np.maximum(enhance_mask[sl], rg["mask_crop"])

    global_result = local_result = None
    if enhance:
        global_result, local_result = enhance_image(image, enhance_mask, s.clip_limit)

    summary = summarize(regions, H * W, s)
    return AnalysisResult(s, gray, regions, dict(s.thresholds), heat, low_mask, enhance_mask,
                          global_result, local_result, summary, window=int(round(win / scale)))


def enhance_image(image: np.ndarray, mask: np.ndarray, clip_limit: float):
    """Toàn cục: cân bằng histogram (HE) trên kênh L. Cục bộ: CLAHE chỉ trộn vào vùng thấp."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    global_l = cv2.equalizeHist(l)
    global_result = cv2.cvtColor(cv2.merge((global_l, a, b)), cv2.COLOR_LAB2BGR)

    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l)
    # Làm mềm mặt nạ (≈4% cạnh ngắn) để không lộ đường nối giữa vùng được/không được tăng cường.
    feather = _odd(max(3, int(min(mask.shape) * 0.04)))
    soft = np.clip(cv2.GaussianBlur(mask.astype(np.float32), (feather, feather), feather / 4), 0, 1)
    mixed_l = np.clip(l.astype(np.float32) * (1 - soft) + enhanced_l.astype(np.float32) * soft, 0, 255)
    local_result = cv2.cvtColor(cv2.merge((mixed_l.astype(np.uint8), a, b)), cv2.COLOR_LAB2BGR)
    return global_result, local_result


# ---------------------------------------------------------------------------
# Tổng hợp & đánh giá theo ứng dụng
# ---------------------------------------------------------------------------
def summarize(regions: list, total_area: int, s: Settings) -> dict:
    cause_area = {k: 0 for k in CAUSES}
    for rg in regions:
        if rg["low"]:
            cause_area[rg["cause"]] += rg["area"]
    low_area = sum(cause_area.values())
    pct = lambda a: 100.0 * a / max(total_area, 1)
    summary = {
        "n_regions": len(regions),
        "n_low": sum(1 for r in regions if r["low"]),
        "low_pct": pct(low_area),
        "low_pct_excl_flat": pct(low_area - cause_area["flat"]),
        "cause_pct": {k: pct(v) for k, v in cause_area.items()},
    }
    summary["verdict"], summary["level"] = assess(summary, s.preset)
    return summary


def assess(summary: dict, preset: str):
    """Trả về (câu đánh giá, mức: good / warn / bad)."""
    low = summary["low_pct_excl_flat"]
    dark = summary["cause_pct"]["dark"]
    if preset == "document":
        if low < 10:
            return f"Phù hợp để OCR ({low:.1f}% diện tích chữ bị nhạt)", "good"
        if low < 30:
            return f"Nên tăng cường trước khi OCR ({low:.1f}% vùng nhạt)", "warn"
        return f"Chất lượng kém – nên chụp/quét lại ({low:.1f}% vùng nhạt)", "bad"
    if preset == "night":
        if dark > 40:
            return f"Thiếu sáng nghiêm trọng ({dark:.1f}% tối) – tăng phơi sáng / bật hồng ngoại", "bad"
        if low > 25:
            return f"Tương phản kém ({low:.1f}%) – nên tăng cường khung hình", "warn"
        return f"Khung hình đạt ({low:.1f}% vùng thấp)", "good"
    if preset == "xray":
        if low < 10:
            return f"Phim rõ – chỉ {low:.1f}% vùng mô tương phản thấp", "good"
        if low < 50:
            return f"{low:.1f}% vùng mô tương phản thấp – đã tăng cường CLAHE cục bộ", "warn"
        return f"{low:.1f}% vùng mô tương phản thấp – nên chụp lại hoặc chỉnh mức cửa sổ", "bad"
    if low < 15:
        return f"Tương phản tốt ({low:.1f}% diện tích cần cải thiện)", "good"
    if low < 40:
        return f"Tương phản trung bình ({low:.1f}% diện tích cần cải thiện)", "warn"
    return f"Tương phản kém ({low:.1f}% diện tích cần cải thiện)", "bad"


# ---------------------------------------------------------------------------
# Vẽ kết quả lên ảnh
# ---------------------------------------------------------------------------
LOW_COLOR = (40, 40, 230)
OK_COLOR = (0, 180, 0)
ROI_COLOR = (0, 215, 255)


def heat_overlay(image: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    colored = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    return cv2.addWeighted(image, 1 - alpha, colored, alpha, 0)


def heat_image(heat: np.ndarray) -> np.ndarray:
    return cv2.applyColorMap(heat, cv2.COLORMAP_JET)


def draw_regions(image: np.ndarray, regions: list, selected_id=None, roi=None, show_ok=True) -> np.ndarray:
    out = image.copy()
    H, W = out.shape[:2]
    t = max(1, round(max(H, W) / 700))
    fs = max(0.45, max(H, W) / 1400)
    for rg in regions:
        if not rg["low"] and not show_ok:
            continue
        color = LOW_COLOR if rg["low"] else OK_COLOR
        th = t * 3 if rg["id"] == selected_id else t
        if rg["contour"] is not None:
            cv2.drawContours(out, rg["contour"], -1, color, th, cv2.LINE_AA)
        else:
            cv2.rectangle(out, (rg["x1"], rg["y1"]), (rg["x2"] - 1, rg["y2"] - 1), color, th)
        if rg["low"]:
            label = rg["id"] if rg["kind"] == "region" else "LOW"
            cv2.putText(out, label, (rg["x1"] + 4 * t, rg["y1"] + int(22 * fs * 1.6)),
                        cv2.FONT_HERSHEY_SIMPLEX, fs, color, max(1, t + 1), cv2.LINE_AA)
    if roi is not None:
        th = t * 3 if selected_id == "ROI" else t * 2
        cv2.rectangle(out, (roi["x1"], roi["y1"]), (roi["x2"] - 1, roi["y2"] - 1), ROI_COLOR, th)
        cv2.putText(out, "ROI", (roi["x1"] + 4 * t, roi["y1"] + int(22 * fs * 1.6)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, ROI_COLOR, max(1, t + 1), cv2.LINE_AA)
    return out
