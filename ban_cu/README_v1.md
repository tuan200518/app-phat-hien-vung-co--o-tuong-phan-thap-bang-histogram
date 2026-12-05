# Ứng dụng phát hiện vùng có độ tương phản thấp

 1. Công nghệ
- Python 3.10 trở lên
- OpenCV: đọc ảnh, chuyển đổi không gian màu, CLAHE và xử lý ảnh
- NumPy: tính toán thống kê và histogram
- Pillow: hiển thị ảnh trong giao diện Tkinter
- Matplotlib: vẽ histogram
- Tkinter: giao diện đồ họa

 2. Cài đặt
Mở Terminal tại thư mục dự án và chạy:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Nếu dùng macOS/Linux, lệnh kích hoạt môi trường ảo là:
```bash
source .venv/bin/activate
```

 3. Chạy ứng dụng
```bash
python main.py
```

 4. Cách sử dụng
1. Chọn **Mở ảnh** để tải ảnh cần phân tích.
2. Chọn số hàng và số cột để chia ảnh thành các vùng nhỏ.
3. Điều chỉnh **Ngưỡng độ lệch chuẩn**. Vùng có độ lệch chuẩn thấp hơn ngưỡng được đánh dấu là vùng tương phản thấp.
4. Nhấn **Phân tích & xử lý**.
5. Quan sát ba ảnh: ảnh gốc, tăng tương phản toàn ảnh và tăng tương phản cục bộ.
6. Chọn một dòng trong bảng để xem histogram của vùng tương ứng.
7. Nhấn nút lưu để xuất ảnh kết quả.

 5. Nguyên lý xử lý
- Ảnh được chuyển sang ảnh xám để tính thống kê cường độ sáng.
- Mỗi vùng được đánh giá bằng độ lệch chuẩn (standard deviation) và dải sáng P95-P5.
- Độ lệch chuẩn càng thấp thì mức biến thiên cường độ sáng trong vùng càng nhỏ, thường biểu thị độ tương phản thấp.
- Tăng tương phản toàn ảnh: áp dụng CLAHE trên kênh độ sáng L của không gian màu LAB.
- Tăng tương phản cục bộ: tạo ảnh CLAHE ứng viên, sau đó chỉ trộn kết quả tăng cường vào các ô được phát hiện có tương phản thấp. Mặt nạ được làm mượt để giảm đường nối giữa các vùng.

 6. Lưu ý
- Ngưỡng 25 chỉ là giá trị khởi đầu; nên điều chỉnh tùy ảnh và nội dung ảnh.
- Độ lệch chuẩn phụ thuộc nội dung ảnh, kích thước vùng và ánh sáng; đây là chỉ số thực nghiệm, không phải ngưỡng phổ quát.
- CLAHE tăng cường tương phản cục bộ nhưng có thể làm rõ nhiễu nếu ảnh nhiễu mạnh.
