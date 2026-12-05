# Ứng dụng phát hiện vùng có độ tương phản thấp bằng histogram

## 1. Công nghệ
- Python 3.10 trở lên
- OpenCV: đọc ảnh, không gian màu LAB, cân bằng histogram, CLAHE, hình thái học, webcam
- NumPy: tính histogram và các chỉ số thống kê (vector hóa cho cửa sổ trượt)
- Pillow: hiển thị ảnh trong Tkinter
- Matplotlib: vẽ histogram, xuất báo cáo PDF
- Tkinter: giao diện đồ họa

## 2. Cấu trúc thư mục
| Tệp | Vai trò |
|---|---|
| `main.py` | Giao diện chính, hộp thoại xử lý hàng loạt |
| `contrast_core.py` | Lõi xử lý: chỉ số từ histogram, cửa sổ trượt, ngưỡng tự động, phân loại nguyên nhân, tăng cường, preset ứng dụng |
| `reporting.py` | Xuất báo cáo PDF, xử lý hàng loạt và xuất CSV |
| `webcam_view.py` | Cửa sổ phân tích webcam theo thời gian thực |
| `tao_anh_mau.py` | Tạo bộ ảnh mẫu tổng hợp trong `anh_mau/` để demo và kiểm chứng |
| `ban_cu/` | Bản sao lưu phiên bản 1 |

## 3. Cài đặt
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Trên macOS/Linux kích hoạt môi trường bằng `source .venv/bin/activate`.

## 4. Chạy ứng dụng
```bash
python main.py
python tao_anh_mau.py   # (tùy chọn) tạo 6 ảnh mẫu để thử
```

## 5. Cách sử dụng
1. Chọn **Ứng dụng** (preset): Mặc định, X-quang, Tài liệu trước OCR, Camera đêm. Preset sẽ tự đặt các tham số phù hợp.
2. **Mở ảnh**: ảnh được phân tích ngay. Sau khi chỉnh tham số, nhấn **Phân tích & xử lý** để chạy lại.
3. Chọn **Chế độ**:
   - *Lưới ô cố định*: chia ảnh thành hàng × cột như phiên bản 1.
   - *Cửa sổ trượt (heatmap)*: tính chỉ số quanh từng điểm ảnh, rồi khoanh đúng hình dạng vùng tương phản thấp.
4. Chọn **Tiêu chí** (độ lệch chuẩn, RMS, Michelson, entropy, dải sáng P95−P5, hoặc kết hợp) và cách đặt **Ngưỡng** (thủ công, Otsu, hoặc TB − 1σ).
5. **Khung 1 hiển thị**: ảnh gốc, heatmap chồng lên ảnh gốc, hoặc chỉ heatmap.
6. Tương tác với ảnh:
   - **Nhấp** vào ảnh để chọn vùng và xem histogram của vùng đó.
   - **Kéo chuột** để chọn một vùng tùy ý (ROI) và đo chỉ số của nó.
   - **Chuột phải** để xóa ROI.
7. Xuất kết quả:
   - **Lưu ảnh cục bộ / toàn cục / heatmap**.
   - **Xuất báo cáo PDF**: ảnh, heatmap, kết luận, bảng chỉ số và histogram từng vùng.
8. **Xử lý hàng loạt**: chọn thư mục ảnh. Chương trình lưu ảnh tăng cường, ảnh heatmap, `tong_hop.csv` và `chi_tiet_vung.csv` (mở bằng Excel). Có thể xuất thêm PDF cho từng ảnh.
9. **Webcam**: phân tích theo thời gian thực và cảnh báo khi khung hình thiếu sáng hoặc tương phản thấp. Nút *Chụp & phân tích chi tiết* gửi khung hình sang cửa sổ chính.

## 6. Nguyên lý xử lý

### 6.1 Các chỉ số tương phản, đều tính từ histogram 256 mức xám
Gọi h(i) là số pixel có mức xám i, N là tổng số pixel, p(i) = h(i)/N.

| Chỉ số | Công thức | Ý nghĩa |
|---|---|---|
| Trung bình μ | Σ i·p(i) | Độ sáng chung |
| Độ lệch chuẩn σ | √(Σ (i−μ)²·p(i)) | Độ phân tán mức xám |
| RMS contrast | σ / 255 | σ chuẩn hóa về [0, 1] |
| P5, P95 | mức xám tại 5% và 95% của histogram tích lũy | Bỏ qua 5% nhiễu ở mỗi đầu |
| Dải sáng | P95 − P5 | Độ rộng histogram |
| Michelson | (P95 − P5) / (P95 + P5) | Tương phản tương đối so với độ sáng |
| Entropy | −Σ p(i)·log₂ p(i) | Lượng thông tin; histogram hẹp/nhọn thì entropy thấp |

Chế độ **Kết hợp**: vùng bị đánh giá thấp khi ít nhất 2 trong 3 tiêu chí (σ, entropy, dải sáng) thấp hơn ngưỡng.

### 6.2 Cửa sổ trượt và heatmap
- Ảnh được thu nhỏ (cạnh dài ≤ 1024 px). Một cửa sổ vuông (mặc định 10% cạnh ngắn) trượt với bước bằng ¼ cửa sổ. Mỗi vị trí có histogram riêng, từ đó tính các chỉ số trên.
- Bản đồ chỉ số được nội suy về kích thước ảnh. Heatmap hiển thị `1 − giá_trị / (2 × ngưỡng)`: màu xanh lá ứng với đúng ngưỡng, càng đỏ thì tương phản càng thấp.
- Mặt nạ "dưới ngưỡng" được làm sạch bằng phép mở/đóng hình thái học. Sau đó lọc các thành phần liên thông và bỏ vùng nhỏ hơn 0,4% diện tích ảnh.

### 6.3 Ngưỡng tự động
- **Otsu**: áp dụng phương pháp Otsu lên *phân bố của chỉ số* (giá trị của các ô hoặc các cửa sổ). Ngưỡng là giá trị chia tập này thành hai nhóm "tương phản thấp" và "tương phản cao" với phương sai giữa hai nhóm lớn nhất.
- **TB − 1σ**: ngưỡng bằng trung bình chỉ số trừ đi một độ lệch chuẩn.
- Ngưỡng tự động bị giới hạn bởi một mức trần (ví dụ σ ≤ 40), để ảnh vốn có tương phản tốt không bị chia đôi một cách gượng ép.

### 6.4 Phân loại nguyên nhân
Ở chế độ cửa sổ trượt, nguyên nhân được xác định cho **từng pixel** từ histogram cửa sổ quanh pixel đó. Mỗi vùng chỉ mang một nguyên nhân:

| Nguyên nhân | Điều kiện |
|---|---|
| Nền phẳng (đồng màu) | P95 − P5 < ngưỡng phẳng (mặc định 8) |
| Thiếu sáng | μ < 70 |
| Dư sáng / nhạt màu | μ > 185 |
| Mờ / sương | còn lại: dải xám hẹp ở vùng tông trung bình |

Vùng nền phẳng (trời, giấy trắng, nền đen của phim) mặc định **không được tăng cường** để tránh khuếch đại nhiễu, và không tính vào kết luận.

### 6.5 Tăng cường
- **Toàn ảnh**: cân bằng histogram (Histogram Equalization) trên kênh L của không gian LAB.
- **Cục bộ**: áp dụng CLAHE trên kênh L, rồi chỉ trộn kết quả vào các vùng tương phản thấp. Mặt nạ trộn được làm mềm (Gaussian, khoảng 4% cạnh ngắn) để không lộ đường nối.

## 7. Ứng dụng thực tế (preset)
| Preset | Thiết lập chính | Kết luận đưa ra |
|---|---|---|
| Mặc định | Lưới 3×3, σ < 25 | Tốt / Trung bình / Kém theo % diện tích thấp |
| Ảnh y tế (X-quang) | Cửa sổ 6%, σ < 14, CLAHE 3.0; hỗ trợ ảnh 16-bit | % vùng mô tương phản thấp |
| Tài liệu trước OCR | Cửa sổ 5%, P95−P5 < 70, ngưỡng phẳng 15 | Phù hợp OCR / nên tăng cường / nên chụp lại |
| Camera đêm / giám sát | Cửa sổ 8%, σ theo Otsu, CLAHE 3.5 | Cảnh báo thiếu sáng nghiêm trọng (> 40% tối) |

## 8. Lưu ý
- Các ngưỡng mặc định là giá trị thực nghiệm, không phải ngưỡng phổ quát. Nên chỉnh theo từng loại ảnh, hoặc dùng ngưỡng tự động.
- Kích thước cửa sổ ảnh hưởng mạnh đến kết quả. Cửa sổ nhỏ bắt được chi tiết nhưng nhạy với nhiễu; cửa sổ lớn cho kết quả mượt nhưng có thể bỏ sót vùng nhỏ.
- CLAHE có thể làm rõ nhiễu nếu ảnh nhiễu mạnh, đặc biệt là ảnh chụp đêm.
- Ở chế độ cửa sổ trượt, chỉ số trong bảng được tính trên **toàn vùng**, còn nguyên nhân được xác định **cục bộ**. Vì vậy một vùng "nền phẳng" lớn vẫn có thể có dải sáng toàn vùng khá rộng (ví dụ do bóng đổ thay đổi từ từ).
- Ứng dụng đọc/ghi được ảnh có đường dẫn tiếng Việt.
