# Kiến trúc tiện ích phân tích nội dung web

## Phân công xử lý

- **Extension Manifest V3:** popup nhận thao tác, Content Script lấy snapshot DOM và media, service worker xử lý sự kiện tab và badge. `MutationObserver` cập nhật danh sách ảnh/video khi trang thay đổi.
- **YuNet ở client:** popup dùng ONNX Runtime Web/WASM để lọc frame video. Session được giữ lại giữa các frame; thời gian khởi tạo được tách khỏi thời gian warm inference. Chỉ frame qua lọc được gửi cho RetinaFace. Mục tiêu dưới 25 ms/frame chưa được xác nhận trên thiết bị triển khai.
- **FastAPI:** schema kiểm tra payload và giới hạn request. Pipeline gọi adapter Deepfake hoặc Phishing. REST API là đường giao tiếp; không có Triton hoặc TensorRT trong cấu hình này.
- **Deepfake adapter:** mặc định nạp checkpoint Keras DINOv2 ViT-B/14 + block-DCT, seed 42; đầu vào là crop RGB 380 × 380 và đầu ra là fused. Checkpoint được cung cấp ngoài repository tại DINOV2_CHECKPOINT_PATH; sidecar JSON cho phép kiểm tra SHA-256 và ghi provenance. RetinaFace chạy ONNX Runtime để tìm tối đa 10 khuôn mặt, mở rộng hộp phát hiện 30%, rồi chấm từng crop. Điểm ảnh lấy từ khuôn mặt có điểm cao nhất; phản hồi giữ bbox và điểm riêng của từng mặt. DINOv2 tạo Grad-CAM trên bản đồ đặc trưng DCT-8 12 × 12. Ảnh có hơn 10 mặt có thể bỏ qua mặt nhỏ hơn; ảnh đám đông chưa được đánh giá.
- **Phishing adapter:** đọc `winner` và `fallback` từ `modulePhishing/bundle/runtime.json`; hiện nạp `tfidf_full_vn_6x.joblib` khi có HTML dùng được và `tfidf_url.joblib` khi thiếu/không dùng được HTML. Parser và preprocessing đi cùng bundle. Adapter kiểm tra SHA-256 của artifact model trước khi nạp.
- **ON-4C evidence fusion:** route Full Scan bổ sung lớp luật phân loại bằng bốn nhóm bằng chứng: tín hiệu Phishing, kết quả Deepfake theo ảnh, quan hệ ảnh–hành động trong DOM và tùy chọn so khớp ảnh–ngữ cảnh bằng SigLIP2. Nhãn đầu ra mô tả mức hội tụ, không phải xác suất hay kết luận nhân quả. Khi thiếu SigLIP2, lớp này tiếp tục báo cáo bằng chứng cấu trúc và nêu rõ thành phần chưa có.
- **FusionEngine:** FUSION_STRATEGY=disabled vẫn áp dụng cho điểm rủi ro vô hướng; không trả combined_score hoặc risk_level tổng hợp cho đến khi có tập trang–media ghép cặp để huấn luyện, hiệu chuẩn và kiểm định.

## API hiện có

| Phương thức | Đường dẫn | Mục đích |
|---|---|---|
| GET | `/health` | Trạng thái nạp model và phiên bản adapter. |
| POST | `/api/v1/deepfake/session` | Mở phiên phân tích ảnh/video. |
| POST | `/api/v1/deepfake/analyze` | Phân tích tối đa 10 ảnh trong một yêu cầu. |
| POST | `/api/v1/deepfake/video/analyze` | Phân tích tối đa 10 frame từ đoạn video không quá 120 giây. |
| POST | `/api/v1/phishing/analyze` | Phân tích URL, HTML snapshot, text và thống kê DOM. |
| POST | `/api/v1/fusion/analyze` | Điều phối hai nhánh và trả nhãn ON-4C; điểm rủi ro vô hướng của FusionEngine vẫn tắt. |

Phản hồi phân biệt `COMPLETED`, `PARTIAL`, `NO_DATA`, `MODEL_NOT_CONFIGURED`, `MODEL_ERROR`, `MOCK` và các trạng thái phiên. Client chỉ hiển thị nhãn khi model trả dự đoán hợp lệ; trạng thái thiếu hoặc lỗi không được xem là an toàn.

## Luồng Deepfake

1. Người dùng chọn ảnh hoặc video trong popup. Quét video giới hạn 10 thời điểm trong đoạn được chọn.
2. Với video HTML5 đang hiển thị, Content Script tua và đọc trực tiếp phần tử video qua Canvas API; popup chạy YuNet trên frame. Nguồn bị CORS/DRM chặn hoặc không hiển thị được trả lỗi cho media đó.
3. Nếu có ít hơn ba frame qua bộ lọc, popup trả `NO_DATA` và không gửi frame lên server.
4. Backend gọi RetinaFace trên frame ứng viên, giữ tối đa 10 mặt có hộp phát hiện lớn nhất, mở rộng mỗi hộp 30% rồi resize từng crop RGB về 380 × 380. Nếu có hơn 10 mặt, các mặt nhỏ hơn không được chấm; ảnh đông người chưa được đánh giá.
5. Adapter DINOv2 + block-DCT chấm từng mặt. Điểm ảnh/frame là điểm cao nhất trong các mặt đã xử lý. Score được đánh dấu chưa hiệu chuẩn cho miền web.
6. Kết quả kèm bbox, số mặt, điểm từng mặt, trạng thái, timestamp, thời gian xử lý và Grad-CAM theo từng mặt nếu tạo được.

Ảnh tĩnh hiện chưa qua YuNet; backend tự chạy RetinaFace cho mọi mặt phát hiện được. Iframe video được liệt kê theo metadata nhưng chưa có đường trích frame trong iframe.

Popup có thể bị đóng khi người dùng chuyển tiêu điểm. Vì vậy, thao tác bắt đầu quét chuyển phiên sang tab extension riêng trước khi gửi request. Kết quả từng ảnh được lưu theo tab nguồn và hiển thị trong bảng kết quả trên scanner; đóng tab scanner giữa chừng sẽ hủy phiên.

## Luồng Phishing

Extension gửi URL đã lọc cùng HTML snapshot tối đa 1 MB và các thống kê DOM. Snapshot bỏ script, thuộc tính sự kiện và giá trị input/textarea/select. Backend không truy cập URL và không thực thi JavaScript. Parser trong bundle tạo record theo đúng cấu hình training.

- HTML sử dụng được: `tfidf_full_vn_6x.joblib`, Platt calibrator và threshold `0.8480659565254677`.
- HTML thiếu hoặc không dùng được: `tfidf_url.joblib`, Platt calibrator và threshold `0.9065823486702311`.
- Calibration được khớp theo cohort nguồn của bundle; không đại diện cho prevalence trên lưu lượng web.
- Giải thích là đóng góp tuyến tính ở thang logit thô. Đây không phải xác suất độc lập của từng feature.

Heuristic chạy tách khỏi model. Các dấu hiệu URL hình thái và từ khóa có trọng số thấp, với tổng tối đa lần lượt 15 và 12 điểm. URL được đối chiếu với snapshot OpenPhish Community cục bộ còn mới bằng hostname, đường dẫn và query chính xác; scheme và fragment được bỏ qua. Không có matching gần đúng theo domain vì shared hosting có thể chứa cả trang hợp lệ lẫn độc hại. Hit mặc định có trọng số 100 trong thang heuristic riêng; có thể cấu hình qua `PHISHING_RULE_POINTS`. Snapshot được tải thủ công bằng `backend/scripts/update_phishing_feed.py`, bị loại khỏi Git và tự ngừng sử dụng khi quá 36 giờ. Backend chỉ đọc file cục bộ, không gửi URL cần phân tích tới nguồn feed và không truy cập đích URL. Một số giá trị query nhạy cảm được lọc trước khi URL tới backend, nên hit cần đúng giá trị đó có thể không khớp.

## Dữ liệu và quyền riêng tư

- Lệnh chạy Uvicorn trong hướng dẫn chỉ bind loopback và endpoint là `http://localhost:8000`. `HOST=0.0.0.0` trong `.env.example` có thể mở server ra toàn bộ interface khi chạy `python main.py`; `ALLOWED_ORIGINS=*` chấp nhận mọi origin. Chỉ dùng các giá trị này trong môi trường phát triển có kiểm soát; khi triển khai phải giới hạn bind/origin và có xác thực.
- Nếu người dùng cấu hình endpoint từ xa, popup hỏi xác nhận trước khi gửi trang hoặc media.
- Collector không đọc cookie hoặc giá trị người dùng nhập. URL loại user info và fragment; các giá trị query có khóa nhạy cảm bị thay thế.
- Không có chế độ tự quét và gửi dữ liệu ngay khi mở trang. Người dùng chọn chức năng và kích hoạt lượt quét.
- Phân tích ảnh/video phụ thuộc quyền chụp tab và nội dung đang hiển thị; DRM, iframe cross-origin hoặc video chưa tải có thể khiến frame không lấy được.
- Không lưu payload HTML/video lâu dài trong pipeline. Popup chỉ lưu kết quả đã rút gọn theo tab.

## Trạng thái hiệu năng

Backend ghi thời gian xử lý; kết quả video lưu thời gian khởi tạo YuNet riêng với thời gian warm filter. Ngày 30/11/2026, đã smoke-test trên Brave với backend chạy cục bộ: `/health` báo Deepfake và Phishing đã nạp; ảnh mẫu đi qua extension, RetinaFace và ONNX Runtime, có Grad-CAM; lượt Full Scan trả kết quả cho cả hai nhánh và giữ Fusion ở trạng thái chưa cấu hình. Đây là kiểm tra luồng, không phải phép đo độ chính xác hay benchmark. Chưa có phép đo tổng thể trên 100 trang và 50 video, chưa thu CPU/RAM client. Không dùng mục tiêu dưới 25 ms/frame như kết quả đo.

### Smoke test Phishing trên trang công khai

Ngày 30/11/2026, dùng chế độ Phishing trong extension Brave; dữ liệu trang đã lọc được gửi tới backend cục bộ. Cả bảy trang bên dưới trả nhãn `LEGITIMATE`.

| Trang | Điểm hiển thị (/100) | Số dấu hiệu |
|---|---:|---:|
| Wikipedia | 33,6 | 7 |
| Mozilla | 9,1 | 8 |
| GOV.UK | 6,5 | 8 |
| W3C | 0,8 | 8 |
| NASA | 0,2 | 8 |
| Cloudflare | 44,3 | 8 |
| NPR | 0,1 | 8 |

Đây là mẫu kiểm tra chức năng nhỏ, không phải tập đánh giá đại diện. Nhãn hợp lệ được xác định ở mức tên miền; các điểm là đầu ra của model, không phải ước lượng false-positive rate. Cloudflare có điểm cao nhất trong mẫu nhưng vẫn được phân loại `LEGITIMATE`; cần đưa trang này vào tập kiểm định có gán nhãn độc lập trước khi điều chỉnh ngưỡng. BBC không được tính vì trình duyệt nhận `ERR_CONNECTION_REFUSED` khi tải trang.

### Kiểm thử tự động và artifact

Ngày 05/12/2026, 42 test tự động đạt: unit test URL/heuristic/XAI/Fusion, API test bằng adapter giả, kiểm tra nhiều khuôn mặt, manifest/asset/cú pháp JS, smoke test ONNX và bundle Phishing thực. Test artifact xác nhận winner `tfidf_full_vn_6x` và fallback URL. Chúng kiểm tra nạp artifact, shape/score hợp lệ và route; không đánh giá nhãn dự đoán. Chi tiết và lệnh tái lập ở [TESTING.md](../TESTING.md).

Một smoke test artifact cũ dùng model trước khi chuyển sang `tfidf_full_vn_6x` trả `PHISHING` 93,73/100 với HTML fixture rút gọn cho `example.org`. Số liệu này không mô tả winner hiện tại; fixture tối giản cũng không đủ để đánh giá độ chính xác. Cần kiểm tra lại bằng snapshot đầy đủ và tập trang có nhãn độc lập.

Kiểm tra file tham chiếu trong popup phát hiện script ONNX Runtime Web trước đây trỏ tương đối nhầm vào `popup/vendor/`; đường dẫn đã được sửa thành `../vendor/ort/ort.min.js` và có regression test để tránh lỗi quay lại.
