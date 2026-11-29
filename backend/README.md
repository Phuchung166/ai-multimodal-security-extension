# Backend của DeepGuard

Backend FastAPI phục vụ tiện ích mở rộng DeepGuard. Các pipeline dữ liệu và hợp đồng API được tách biệt với kiến trúc mô hình, framework và định dạng weights. Hiện repository chưa đóng gói hoặc cấu hình mô hình Phishing để chạy.

## Khởi chạy

```powershell
cd D:\DATN\backend
.\venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
```

Tài liệu API xem tại `http://localhost:8000/docs`; trạng thái sẵn sàng của adapter xem tại `http://localhost:8000/health`.

## Tình trạng mô hình

Khi chưa có file mô hình, các endpoint Deepfake và Phishing vẫn kiểm tra, tiền xử lý đầu vào rồi trả `MODEL_NOT_CONFIGURED`, với điểm mô hình để trống. Nhánh Phishing còn trả riêng các chỉ báo luật tạm thời `HEURISTIC_ONLY` và điểm heuristic; đây không phải dự đoán AI hay xác suất đã hiệu chuẩn, và mức Low không có nghĩa là Safe. Điểm heuristic không được dùng trong Fusion toàn diện. Cờ cũ `DEMO_MODE` bị bỏ qua. Chỉ `MOCK_ADAPTERS=true` mới bật mô hình giả lập tích hợp có gắn nhãn rõ ràng; đầu ra giả lập không được kết hợp thành điểm rủi ro Fusion.

Fusion toàn diện mặc định dùng `FUSION_STRATEGY=disabled`. Backend trả kết quả và bằng chứng của từng nhánh nhưng chưa có điểm tổng hợp cho đến khi cả hai nhánh mô hình sẵn sàng và chiến lược đã cấu hình trả về điểm hiệu chuẩn cùng tập dữ liệu kiểm định và metadata hiệu chuẩn. Phần giải thích XAI của mô hình chỉ hiển thị khi adapter cung cấp bằng chứng; giải thích từ luật luôn được ghi rõ là heuristic.

Các ngưỡng luật Phishing hiện là tạm thời, có thể cấu hình bằng `PHISHING_RISK_MEDIUM`, `PHISHING_RISK_HIGH`, `PHISHING_RISK_CRITICAL`. Có thể ghi đè trọng số điểm bằng biến môi trường JSON `PHISHING_RULE_POINTS`. Pipeline không truy cập URL của trang, không đọc giá trị trong biểu mẫu và không lưu phần văn bản đã thu thập.

Xem [ARCHITECTURE.md](ARCHITECTURE.md) để biết về pipeline đầu vào, hợp đồng adapter, đường dẫn/cấu hình phiên bản mô hình, trạng thái phản hồi API, các chế độ quét và bước tích hợp. Giữ nguyên các thư mục mô hình hiện có `../moduleDeepfake` và `../modulePhishing`.
