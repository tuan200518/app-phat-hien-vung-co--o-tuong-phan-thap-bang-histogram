"""Tạo bộ ảnh mẫu tổng hợp để thử các chế độ / ứng dụng của chương trình.

Chạy:  python tao_anh_mau.py    → ảnh được lưu trong thư mục anh_mau/
Mỗi ảnh cố tình chứa một loại vùng tương phản thấp đã biết trước (tối, chói, sương, chữ nhạt…),
nên có thể dùng để kiểm chứng kết quả phát hiện.
"""

import os

import cv2
import numpy as np

from contrast_core import imwrite_unicode

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "anh_mau")
rng = np.random.default_rng(15)


def scene(h=720, w=1080):
    """Cảnh tổng hợp nhiều hình khối, màu sắc và kết cấu – tương phản tốt."""
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), np.float32)
    img[..., 0] = 90 + 80 * xx / w
    img[..., 1] = 120 + 60 * yy / h
    img[..., 2] = 160 - 60 * xx / w
    img = img.astype(np.uint8)
    for _ in range(45):
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        kind = rng.integers(0, 3)
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        if kind == 0:
            cv2.circle(img, (x, y), int(rng.integers(15, 90)), color, -1, cv2.LINE_AA)
        elif kind == 1:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(30, 180)), y + int(rng.integers(30, 160))), color, -1)
        else:
            cv2.line(img, (x, y), (int(rng.integers(0, w)), int(rng.integers(0, h))), color,
                     int(rng.integers(2, 10)), cv2.LINE_AA)
    # Kết cấu nhiều tỉ lệ (giống lá cây, vải, đá…) để vùng "bình thường" có tương phản tốt
    texture = np.zeros((h, w), np.float32)
    for sigma in (1.0, 3.0, 8.0):
        n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigma)
        texture += n / n.std()
    texture *= 26 / texture.std()
    return np.clip(img.astype(np.float32) + texture[..., None], 0, 255).astype(np.uint8)


def compress(img, mask, gain, offset):
    out = img.astype(np.float32)
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 25)[..., None]
    out = out * (1 - soft) + (out * gain + offset) * soft
    return np.clip(out, 0, 255).astype(np.uint8)


def dark_corner():
    img = scene()
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    mask[h // 2:, : w // 2] = 1
    return compress(img, mask, 0.18, 8)


def haze():
    img = scene()
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    mask[:, int(w * 0.55):] = 1
    return compress(img, mask, 0.25, 150)


def overexposed():
    img = scene()
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (w * 2 // 3, h // 3), 230, 1, -1)
    return compress(img, mask, 0.15, 215)


def document():
    h, w = 1100, 850
    paper = np.full((h, w), 238, np.float32) + rng.normal(0, 3, (h, w))
    lines = ["CONG HOA XA HOI CHU NGHIA VIET NAM", "Doc lap - Tu do - Hanh phuc", "",
             "BAO CAO KET QUA THUC NGHIEM", "Nhom 11 - De tai 15", ""] + \
            [f"Dong {i:02d}: Phat hien vung co do tuong phan thap bang histogram muc xam." for i in range(1, 22)]
    ink_layer = np.full((h, w), 255, np.uint8)
    y = 90
    for i, text in enumerate(lines):
        ink = 25 if i < 14 else 205  # nửa dưới: mực rất nhạt (bản in mờ)
        cv2.putText(ink_layer, text, (60, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, ink, 2, cv2.LINE_AA)
        y += 40
    paper = np.minimum(paper, ink_layer.astype(np.float32))
    # Bóng tay/ánh sáng không đều ở góc trên phải
    yy, xx = np.mgrid[0:h, 0:w]
    shadow = np.clip(1 - np.hypot(xx - w, yy) / 520, 0, 1) * 0.6
    paper = paper * (1 - shadow)
    return cv2.cvtColor(np.clip(paper, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def xray():
    h, w = 900, 760
    img = np.full((h, w), 12, np.float32)
    body = np.zeros((h, w), np.float32)
    cv2.ellipse(body, (w // 2, h // 2 + 40), (300, 380), 0, 0, 360, 1, -1)
    body = cv2.GaussianBlur(body, (0, 0), 12)
    img += body * 95
    bones = np.zeros((h, w), np.uint8)
    for k in range(9):  # xương sườn: tương phản cao
        yc = 230 + k * 55
        for side in (-1, 1):
            cv2.ellipse(bones, (w // 2 + side * 120, yc), (130, 26), 0, 180 if side < 0 else 0,
                        360 if side < 0 else 180, 200, 10, cv2.LINE_AA)
    cv2.rectangle(bones, (w // 2 - 18, 140), (w // 2 + 18, 860), 190, -1)  # cột sống
    img = np.maximum(img, bones.astype(np.float32))
    # Vùng mô mềm có tổn thương rất mờ (tương phản thấp)
    lesion = np.zeros((h, w), np.float32)
    cv2.circle(lesion, (w // 2 + 170, 610), 70, 1, -1)
    img += cv2.GaussianBlur(lesion, (0, 0), 20) * 9
    img = cv2.GaussianBlur(img, (0, 0), 2.5) + rng.normal(0, 2.0, (h, w))
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def night():
    img = scene().astype(np.float32) * 0.12 + 6
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    glow = np.exp(-((xx - 820) ** 2 + (yy - 160) ** 2) / (2 * 110 ** 2))[..., None]
    img = img * (1 + 5 * glow) + 150 * glow * np.array([0.6, 0.9, 1.0])
    img += rng.normal(0, 4, img.shape)  # nhiễu cảm biến khi thiếu sáng
    return np.clip(img, 0, 255).astype(np.uint8)


SAMPLES = {
    "1_canh_toi_mot_goc.png": dark_corner,
    "2_suong_mu_nua_phai.png": haze,
    "3_chay_sang_mot_vung.png": overexposed,
    "4_tai_lieu_chu_nhat.png": document,
    "5_xquang_gia_lap.png": xray,
    "6_camera_dem.png": night,
}

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, fn in SAMPLES.items():
        imwrite_unicode(os.path.join(OUT, name), fn())
        print("Đã tạo", os.path.join("anh_mau", name))
