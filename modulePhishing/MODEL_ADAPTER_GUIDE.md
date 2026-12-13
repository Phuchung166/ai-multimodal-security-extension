# Bundle phishing đang tích hợp

## Tài sản

Bundle model/runtime đang tích hợp nằm tại `modulePhishing/bundle/`:

- `models/tfidf_full_vn_6x.joblib`: model chính hiện được backend chọn cho URL cùng HTML có thể phân tích.
- `models/tfidf_full.joblib`: model khác có trong bundle, không phải classifier chính đang chạy.
- `models/tfidf_url.joblib`: fallback khi HTML thiếu hoặc không dùng được.
- `runtime.json`, `preprocess.json`, `dataset_extract.py`, `classical.py` và `common.py`: parser, ngưỡng, calibration và preprocessing.
- `manifest.json`: hash các file model và mã nguồn cần thiết.

Adapter xác minh SHA-256 của model trước khi nạp. Không thay đổi parser hoặc cấu hình mà không kiểm tra lại tính tương thích với artifact.

## Quy tắc suy luận

Backend adapter đọc winner và fallback từ `runtime.json`. Hiện, khi HTML dùng được, nó nạp `tfidf_full_vn_6x` với Platt calibration và threshold `0.8480659565`. Khi HTML trống hoặc parser báo không dùng được, nó chuyển sang `tfidf_url` với threshold `0.9065823487`. Calibration gắn với cohort nguồn của bundle, không phải prevalence của lưu lượng web; score không nên diễn giải như xác suất ngoài cohort đó.

Giải thích model trả đóng góp tuyến tính ở thang logit thô. Đây không phải xác suất riêng của một đặc trưng. Text, URL và HTML chỉ được dùng trong request; extension loại trường nhập/cookie và xin xác nhận trước khi gửi tới API từ xa.

## Cấu hình và kiểm tra

`backend/.env.example` đặt `PHISHING_MODEL_DIR=../modulePhishing`. Backend đăng ký trực tiếp `services.model_adapters.phishing:PhishingAdapter` cho hai tuyến trên. Sau khi khởi động FastAPI, gọi `GET /health` để xác nhận adapter đã nạp. Thiếu bundle hoặc checksum không khớp sẽ trả trạng thái cấu hình/lỗi thay vì nhãn website.

Đầu ra nhánh phishing chưa được kết hợp thành điểm chung với Deepfake. Giữ `FUSION_STRATEGY=disabled` tới khi có dữ liệu ghép cặp và hiệu chuẩn phù hợp.

## Heuristic và URL công khai

Heuristic được tính độc lập với `tfidf_full_vn_6x` và `tfidf_url`; không cộng điểm heuristic vào nhãn hoặc điểm model. URL dài, nhiều từ khóa hay đặc điểm cấu trúc đơn lẻ chỉ đóng góp ít điểm; nhóm URL bị giới hạn ở 15 điểm, nhóm từ khóa ở 12 điểm. Snapshot OpenPhish Community cục bộ có thể tạo một indicator riêng khi hostname, đường dẫn và query khớp chính xác. Scheme và fragment không tham gia so khớp; không có fuzzy matching theo tên miền để tránh gắn cờ nhầm các dịch vụ shared hosting. Một hit mặc định nhận 100 điểm trong thang heuristic (có thể chỉnh qua `PHISHING_RULE_POINTS`); đây không phải xác suất hay xác nhận từ model.

Tải hoặc cập nhật snapshot từ thư mục gốc bằng `backend/.venv/Scripts/python.exe backend/scripts/update_phishing_feed.py`. File nằm ở `modulePhishing/data/openphish_community.txt`, bị Git bỏ qua và chỉ được dùng tối đa 36 giờ kể từ lần tải. Collector đã lọc một số giá trị query nhạy cảm trước khi gửi URL tới backend; nếu feed chỉ khớp khi có đúng giá trị đã bị lọc, hệ thống có thể không tìm thấy hit. Không có hit không đồng nghĩa trang an toàn. OpenPhish Community Feed dành cho nghiên cứu học thuật/cá nhân theo [điều khoản nguồn](https://www.openphish.com/terms.html); không đưa dữ liệu feed vào gói phát hành hoặc phân phối lại.
