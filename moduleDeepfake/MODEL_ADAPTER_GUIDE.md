# Deepfake model trong backend

## Model đang được cấu hình

Backend hiện chọn **DINOv2 ViT-B/14 kết hợp nhánh đặc trưng block-DCT đa tỉ lệ (8 và 16)**. Adapter `services.model_adapters.dinov2:Dinov2Adapter` nhận từng crop khuôn mặt từ RetinaFace, chạy checkpoint Keras đã huấn luyện và đọc đầu ra `fused`.

Checkpoint nằm tại:

```text
moduleDeepfake/weights/dinov2_frequency_selected.keras
moduleDeepfake/weights/dinov2_frequency_selected.json
```

File Keras khoảng 580 MB và được `.gitignore` loại khỏi Git. Tệp JSON kèm theo ghi hash SHA-256, lần chạy được chọn, epoch tốt nhất và cấu hình runtime. Loader đối chiếu hash trước khi nạp checkpoint. Để khôi phục từ gói kết quả Kaggle:

```powershell
python moduleDeepfake/extract_dinov2_checkpoint.py --archive "C:\path\to\results.zip"
```

Script chỉ trích xuất checkpoint DINOv2/frequency đã chọn, xác nhận kích thước và SHA-256 với `state.json`, sau đó ghi tệp provenance cạnh checkpoint. Nếu file đã có, script dừng để tránh ghi đè; chỉ thêm `--overwrite` khi chủ động thay checkpoint.

## Tiền xử lý và dự đoán

RetinaFace tìm tối đa 10 khuôn mặt, mở rộng hộp 30% và tạo crop RGB 380 × 380. Crop đi vào hai nhánh: nhánh DINOv2 dùng converter đã lưu để resize về 224 × 224 và chuẩn hóa kênh; nhánh tần số giữ kích thước crop, tính block-DCT ở kích thước 8 và 16. Mô hình hợp nhất hai biểu diễn để tạo đầu ra `fused`. Khi nạp checkpoint, `DINOV2ImageConverterCompat` thực hiện các phép resize/scale/offset đúng theo cấu hình đã lưu mà không cần phần TensorFlow Text chỉ phục vụ xử lý văn bản. Adapter đọc `fused` làm điểm dự đoán, trả về thang 0–100 và gắn kiểu `MODEL_SCORE_UNCALIBRATED`. Vì vậy điểm số không được diễn giải như xác suất đã hiệu chuẩn trên ảnh web.

Mỗi mặt được chấm riêng. Kết quả ảnh lấy điểm cao nhất trong các mặt được xử lý và giữ lại bbox, nhãn, điểm cùng Grad-CAM của từng mặt. Nếu ảnh có nhiều hơn 10 mặt, các mặt còn lại có thể bị bỏ qua. Không phát hiện được mặt thì trả `NO_DATA`; lỗi nạp model hoặc suy luận được trả thành trạng thái lỗi, không quy thành ảnh thật.

Grad-CAM được tạo từ feature map DCT-8 (lưới 12 × 12) đối với đầu ra `fused`. Lựa chọn này giữ đúng đường đồ thị của checkpoint đã lưu và cho biết vùng không gian mà nhánh tần số đóng góp vào kết quả hợp nhất. Bản đồ biểu thị ảnh hưởng tương đối tới đầu ra; nó không khoanh chính xác vùng bị chỉnh sửa và không chứng minh quan hệ nhân quả.

## Chọn model và chạy backend

`backend/config.py` đặt DINOv2 làm model mặc định. Các giá trị tương ứng trong `backend/.env.example` là:

```dotenv
ACTIVE_MODEL=dinov2_frequency
DEEPFAKE_DEFAULT_DETECTOR=dinov2_frequency
DEEPFAKE_ADAPTER=services.model_adapters.dinov2:Dinov2Adapter
DINOV2_CHECKPOINT_PATH=../moduleDeepfake/weights/dinov2_frequency_selected.keras
```

Cài dependency bằng `backend/requirements.txt`; phiên bản `keras-hub` cần khớp với metadata của checkpoint. Sau khi khởi động, kiểm tra `GET /health`: model Deepfake phải có `loaded=true`, đường dẫn artifact trỏ tới file `.keras` và version là `dinov2-vit-b14-frequency-hidf-gravex-segdeep-seed42`.

Checkpoint Xception + block-DCT DeepFakeFusion-399K và adapter ONNX cũ vẫn có thể dùng làm phương án đối chiếu. Khi chọn lại model này, đặt đồng bộ `ACTIVE_MODEL=xception_frequency_v2_deepfakefusion`, `DEEPFAKE_ADAPTER=services.model_adapters.deepfake:DeepfakeAdapter` và `DEEPFAKE_MODEL_VERSION=xception-frequency-v2-deepfakefusion-399k-seed42-onnx`; cần có cặp ONNX/H5 đúng phiên bản.

## Phạm vi số liệu

Provenance của checkpoint ghi nhận lần chạy `hidf_200k_segdeep_dinov2_frequency_fine_lr_5e-6`, epoch tốt nhất 3, validation ROC-AUC 0,981596. Đây là giá trị validation trong gói thí nghiệm; không thay thế đánh giá test độc lập hoặc kiểm định ngoài miền. Muốn báo cáo chất lượng triển khai cần chấm trên split test chưa dùng khi chọn checkpoint, tách theo nguồn/người và áp dụng cùng quy trình crop RetinaFace như backend.
