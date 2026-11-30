# Model Deepfake đang tích hợp

## Tài sản

- Checkpoint: `weights/xception_frequency_v2_selected.weights.h5`
- Provenance: `weights/selected_weights_provenance.json`
- Graph tham chiếu: `frequency_model.py`
- Artifact suy luận: `weights/xception_frequency_v2_selected.onnx`
- Model tag: `xception_frequency_v2`, seed 42

Checkpoint được lấy từ gói `archive.zip`. Metadata ghi epoch 8 được chọn theo ROC-AUC video-level trên FF++ validation, giá trị 0,874744. File weights có SHA-256 trong provenance; kiểm tra hash nếu thay file.

## Tiền xử lý và đầu ra

Backend chạy RetinaFace bằng ONNX Runtime để tìm tối đa 10 mặt có hộp phát hiện lớn nhất, mở rộng từng hộp 30% và resize từng crop RGB về 380 × 380. Model Xception + block-DCT được gọi riêng cho từng mặt; nhánh không gian resize tiếp về 299 × 299 trước Xception, nhánh tần số tính block-DCT với block 8 và 16, adapter lấy đầu ra `fused`. Điểm ảnh trả về là điểm cao nhất trong các mặt đã chấm, kèm bbox và điểm của từng mặt. Nếu ảnh có hơn 10 mặt, các mặt nhỏ hơn có thể không được xử lý; chưa có đánh giá trên ảnh đám đông. Checkpoint H5 là nguồn để xuất ONNX và dựng Grad-CAM tham chiếu bằng Keras; điểm trả về API lấy từ model ONNX.

Ngưỡng 0,5 hiện chỉ là giá trị tạm thời. Score được đánh dấu `MODEL_SCORE_UNCALIBRATED` cho dữ liệu web. Nếu không tìm thấy mặt, adapter trả `NO_DATA`, không trả nhãn ảnh thật. Grad-CAM dùng đầu ra fused của graph Keras tham chiếu, được tạo cho từng crop khi khả dụng; đây là bản đồ quan sát, không phải lời giải thích nhân quả. Khi chỉ có ONNX mà thiếu H5, suy luận vẫn chạy nhưng Grad-CAM không khả dụng. `MOCK` là trạng thái kiểm thử riêng, không phải kết quả model.

## Cấu hình

`backend/.env.example` đặt:

```dotenv
ACTIVE_MODEL=xception_frequency_v2
DEEPFAKE_MODEL_DIR=../moduleDeepfake
DEEPFAKE_MODEL_VERSION=xception-frequency-v2-seed42-onnx
DEEPFAKE_THRESHOLD=0.5
```

Backend cần artifact `xception_frequency_v2_selected.onnx` để suy luận. Có thể tái xuất từ checkpoint bằng `moduleDeepfake/export_selected_onnx.py` sau khi cài `moduleDeepfake/requirements-export.txt`; script so sánh điểm Keras và ONNX trước khi hoàn tất. Giữ nguyên cấu trúc graph, preprocessing và đầu ra đi cùng checkpoint. Sau khi khởi động backend, kiểm tra `GET /health`; smoke test cục bộ qua Brave đã chạy, nhưng chưa phải kiểm định độ chính xác hay benchmark.
