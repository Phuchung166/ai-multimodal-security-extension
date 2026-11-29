# DeepGuard AI

DeepGuard là tiện ích mở rộng cho trình duyệt Chromium, kết hợp với backend FastAPI để phân tích trang web và nội dung đa phương tiện đáng ngờ. Dự án có hai pipeline riêng cho Deepfake và Phishing, cùng luồng Quét toàn diện để thu thập kết quả từ cả hai nhánh.

## Tình trạng mô hình hiện tại

- Đã có adapter Deepfake và đường dẫn nạp mô hình baseline, nhưng repository chưa có weights đã huấn luyện.
- Pipeline Phishing đã trích xuất đặc trưng và chạy các luật heuristic; vẫn cần tích hợp adapter cho mô hình đã huấn luyện.
- Quét toàn diện có thể chạy cả hai nhánh. Fusion đã hiệu chuẩn đang tắt cho đến khi có đầu ra từ cả hai mô hình thật và metadata kiểm định.
- Weights và file cấu hình môi trường cục bộ được loại khỏi commit Git thông thường. Hãy dùng kho lưu trữ mô hình của nhóm hoặc Git LFS cho weights dung lượng lớn.

## Khởi động backend

Chạy các lệnh sau trong PowerShell:

```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python -m uvicorn main:app --reload --port 8000
```

API chạy tại `http://localhost:8000`; trang tài liệu tương tác ở `http://localhost:8000/docs`. Tại `chrome://extensions`, nạp thư mục `extension/` bằng **Load unpacked** rồi đặt URL backend trong phần cài đặt của extension.

## Tích hợp mô hình và tài liệu bàn giao

- [Tổng quan dự án và hướng dẫn bàn giao](PROJECT_OVERVIEW.md)
- [Kiến trúc backend và hợp đồng API](backend/ARCHITECTURE.md)
- [Hướng dẫn adapter mô hình Deepfake](moduleDeepfake/MODEL_ADAPTER_GUIDE.md)
- [Hướng dẫn adapter mô hình Phishing](modulePhishing/MODEL_ADAPTER_GUIDE.md)

Các notebook trong `moduleDeepfake/` và `modulePhishing/` được giữ lại để tham khảo khi phát triển mô hình. Mô hình trong notebook chưa được nối vào backend đang chạy cho đến khi tích hợp adapter, tiền xử lý, nhãn và hợp đồng đầu ra tương ứng.
