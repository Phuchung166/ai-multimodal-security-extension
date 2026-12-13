# Backend phân tích nội dung web

FastAPI cung cấp API cho hai adapter đã cấu hình trong repository:

- Deepfake: mặc định dùng DINOv2 ViT-B/14 + block-DCT, nạp checkpoint Keras tại `../moduleDeepfake/weights/dinov2_frequency_selected.keras` qua KerasHub; RetinaFace tạo crop và Grad-CAM dùng feature map DCT-8 12 × 12. Model Xception + block-DCT DeepFakeFusion-399K và đường ONNX vẫn được giữ để đối chiếu; xem [hướng dẫn model](../moduleDeepfake/MODEL_ADAPTER_GUIDE.md).
- Ảnh có nhiều mặt: RetinaFace chấm riêng tối đa 10 khuôn mặt có hộp phát hiện lớn nhất; điểm ảnh là điểm cao nhất trong số mặt đã chấm. API trả bbox, điểm, nhãn và heatmap theo từng mặt nếu Grad-CAM khả dụng. Nếu có hơn 10 mặt, các mặt nhỏ hơn có thể bị bỏ qua; ảnh đám đông chưa được đánh giá.
- ResNet18 được chạy dưới dạng ONNX Runtime. Checkpoint `.pth` chỉ cần PyTorch trong bước xuất một lần; adapter xác thực hai logits và chạy CPU. Thứ tự lớp mặc định là `ai_images=0`, `real_images=1`; đổi `fake_class_index` nếu notebook ghi thứ tự khác. Đặt `crop_faces=true` nếu notebook huấn luyện trên từng face crop.
- Phishing: `tfidf_full_vn_6x` và `tfidf_url` fallback từ `../modulePhishing/bundle/` (đã đóng gói sẵn trong Git).
- Heuristic Phishing đối chiếu chính xác URL với snapshot OpenPhish Community ở `../modulePhishing/data/openphish_community.txt`. Tải/cập nhật snapshot bằng `python scripts/update_phishing_feed.py` từ thư mục `backend`. File snapshot bị `.gitignore` loại khỏi Git; feed quá 36 giờ không được dùng. Đối chiếu cục bộ không truy cập URL đang quét. Một số giá trị query nhạy cảm bị lọc trước khi gửi API, nên feed entry phụ thuộc vào giá trị bị lọc có thể không khớp.

## Khởi chạy

Tạo môi trường Python 3.11 hoặc 3.12, cài thư viện và chạy từ thư mục này:

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Để xuất checkpoint `.pth` sang ONNX, cài dependency xuất model trong thư mục `backend`:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-export-pth.txt
.\venv\Scripts\python.exe scripts\export_resnet18_pth.py --checkpoint <đường_dẫn_checkpoint>\best_model.pth --output <đường_dẫn_đích>\best_model_resnet18.onnx
```

Script kiểm tra logits PyTorch/ONNX khớp trước khi ghi file đích. Trong `.env`,
khai báo `DEEPFAKE_MODELS` gồm các detector muốn chọn, trỏ `onnx_path` tới file
đã xuất và đặt `DEEPFAKE_DEFAULT_DETECTOR`. Không cần đưa checkpoint hay ONNX vào
Git. Extension chọn model tại
**Cài đặt → Model detector Deepfake**.

Tài liệu API: `http://localhost:8000/docs`. Trạng thái adapter: `http://localhost:8000/health`.

## Chạy test

Từ thư mục `backend`, chạy:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Test API dùng adapter giả; test artifact nạp model ONNX và bundle Phishing thật trong workspace. Xem [TESTING.md](../TESTING.md) để biết phạm vi, artifact cần khôi phục và các giới hạn đánh giá. Bộ test chức năng không thay thế đánh giá độ chính xác trên tập dữ liệu có nhãn.

## Trạng thái và Fusion

Quét toàn trang trả thêm `media_relation` và `multimodal_fusion`. Bộ hợp nhất đang dùng kết hợp cờ Phishing cấp trang, kết quả Deepfake theo từng ảnh, CTA nhạy cảm và quan hệ DOM quanh ảnh. Quan hệ được chia thành `STRONG`, `MODERATE`, `WEAK` hoặc `NONE`; cờ của hai nhánh cùng CTA nhạy cảm chỉ tạo `STRUCTURAL_CONVERGENCE` khi quan hệ DOM mạnh. Quan hệ vừa/yếu trả `REVIEW_RELATIONAL_SUPPORT`; nếu hai nhánh cùng có cờ nhưng không nối được ảnh với CTA thì trả `BRANCH_CONVERGENCE`. API xuất đồ thị và căn cứ theo từng ảnh.

Phương pháp runtime không tải SigLIP2/CLIP và không cần huấn luyện model fusion. `context_text` được giữ làm căn cứ hiển thị; nội dung caption không được encoder chấm khớp. Việc một ảnh và CTA nằm gần nhau trong DOM chỉ là quan hệ cấu trúc, không chứng minh trang dùng ảnh để chứng thực lời mời gọi. Tập trang–media ghép cặp có nhãn vẫn cần thiết nếu muốn huấn luyện và hiệu chuẩn một điểm rủi ro chung.

`/health` báo riêng trạng thái Deepfake và Phishing. Model không nạp được, thiếu ảnh/mặt hoặc lỗi suy luận phải giữ trạng thái phù hợp; các trường hợp đó không được đổi thành nhãn “an toàn”. Nhánh Phishing dùng ngưỡng và calibration trong bundle; kết quả có phạm vi cohort nguồn.

Đầu ra fusion là nhãn cấu trúc, không phải điểm xác suất. Hai điểm model được giữ riêng vì chúng khác thang đo; hệ thống không cộng, lấy trung bình hoặc hiệu chuẩn chúng thành một điểm chung. Phương pháp runtime không tải SigLIP2/CLIP và không cần huấn luyện model fusion.

Xem [ARCHITECTURE.md](ARCHITECTURE.md) để biết luồng xử lý, hợp đồng API và giới hạn triển khai.
