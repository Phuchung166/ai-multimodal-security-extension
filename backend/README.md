# Backend phân tích nội dung web

FastAPI cung cấp API cho hai adapter đã cấu hình trong repository:

- Deepfake: suy luận ONNX Runtime từ graph Xception + block-DCT ở `../moduleDeepfake/weights/xception_frequency_v2_selected.onnx`; checkpoint H5 cùng thư mục dùng cho Grad-CAM tham chiếu.
- Ảnh có nhiều mặt: RetinaFace chấm riêng tối đa 10 khuôn mặt có hộp phát hiện lớn nhất; điểm ảnh là điểm cao nhất trong số mặt đã chấm. API trả bbox, điểm, nhãn và heatmap theo từng mặt nếu Grad-CAM khả dụng. Nếu có hơn 10 mặt, các mặt nhỏ hơn có thể bị bỏ qua; ảnh đám đông chưa được đánh giá.
- Phishing: `tfidf_full` và URL fallback từ `../modulePhishing/bundle/`.
- Heuristic Phishing đối chiếu chính xác URL với snapshot OpenPhish Community ở `../modulePhishing/data/openphish_community.txt`. Tải/cập nhật snapshot bằng `python scripts/update_phishing_feed.py` từ thư mục `backend`. File snapshot bị `.gitignore` loại khỏi Git; feed quá 36 giờ không được dùng. Đối chiếu cục bộ không truy cập URL đang quét. Một số giá trị query nhạy cảm bị lọc trước khi gửi API, nên feed entry phụ thuộc vào giá trị bị lọc có thể không khớp.

## Khởi chạy

Tạo môi trường Python 3.11, cài thư viện và chạy từ thư mục này:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
```

Tài liệu API: `http://localhost:8000/docs`. Trạng thái adapter: `http://localhost:8000/health`.

## Chạy test

Từ thư mục `backend`, chạy:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Test API dùng adapter giả; test artifact nạp model ONNX và bundle Phishing thật trong workspace. Xem [TESTING.md](../TESTING.md) để biết phạm vi, artifact cần khôi phục và các giới hạn đánh giá. Bộ test chức năng không thay thế đánh giá độ chính xác trên tập dữ liệu có nhãn.

## Trạng thái và Fusion

`/health` báo riêng trạng thái Deepfake và Phishing. Model không nạp được, thiếu ảnh/mặt hoặc lỗi suy luận phải giữ trạng thái phù hợp; các trường hợp đó không được đổi thành nhãn “an toàn”. Nhánh Phishing dùng ngưỡng và calibration trong bundle; kết quả có phạm vi cohort nguồn.

`FUSION_STRATEGY=disabled` là cấu hình mặc định. Backend trả kết quả hai nhánh riêng cho tới khi có tập dữ liệu ghép cặp và chiến lược fusion được hiệu chuẩn, kiểm định độc lập.

Xem [ARCHITECTURE.md](ARCHITECTURE.md) để biết luồng xử lý, hợp đồng API và giới hạn triển khai.
