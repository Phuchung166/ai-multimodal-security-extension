# Phishing bundle
Cài môi trường Python theo environment.json và requirements.txt, gồm PyTorch.
Chạy `python predict.py --self-test` để kiểm tra runtime nghiên cứu độc lập.
Backend production hiện dùng `services.model_adapters.phishing:PhishingAdapter`: adapter
đọc `winner`/`fallback` trong runtime.json, nạp classifier joblib qua classical.py và
dùng parser/preprocessing đi kèm bundle. Backend không khởi tạo PhishingRuntime.
Có thể gọi include_embedding=True để lấy embedding Cross-Attention 128 chiều.
HTML là dữ liệu tĩnh từ tab. URL và HTML nên được truyền qua backend của ứng dụng.

Runtime nghiên cứu `PhishingRuntime(directory, classifier=...)` hỗ trợ các classifier liệt kê trong `classifier_options` và phục vụ thử nghiệm/embedding. Model backend đang chọn là `tfidf_full_vn_6x`; fallback là `tfidf_url`. Threshold và calibration đang áp dụng nằm tại `winner_calibration` và `fallback_calibration` trong runtime.json. Đừng nhầm model backend được chọn với lựa chọn mặc định của runtime nghiên cứu.
