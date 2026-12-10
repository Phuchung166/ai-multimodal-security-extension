# Kiến trúc tiện ích phân tích nội dung web

## Phân công xử lý

- **Extension Manifest V3:** popup nhận thao tác, Content Script lấy snapshot DOM và media, service worker xử lý sự kiện tab và badge. `MutationObserver` cập nhật danh sách ảnh/video khi trang thay đổi.
- **YuNet ở client:** popup dùng ONNX Runtime Web/WASM để lọc frame video. Session được giữ lại giữa các frame; thời gian khởi tạo được tách khỏi thời gian warm inference. Chỉ frame qua lọc được gửi cho RetinaFace. Mục tiêu dưới 25 ms/frame chưa được xác nhận trên thiết bị triển khai.
- **FastAPI:** schema kiểm tra payload và giới hạn request. Pipeline gọi adapter Deepfake hoặc Phishing. REST API là đường giao tiếp; không có Triton hoặc TensorRT trong cấu hình này.
- **Deepfake adapter:** model mặc định là DINOv2 ViT-B/14 + block-DCT đa tỉ lệ, nạp checkpoint Keras qua TensorFlow/KerasHub. RetinaFace tìm tối đa 10 mặt, mở rộng hộp 30% và tạo crop RGB 380 × 380. Adapter chấm riêng từng crop bằng đầu ra `fused`; điểm ảnh là điểm cao nhất. Grad-CAM được tạo từ feature map DCT-8 12 × 12 trong nhánh tần số. Xception + block-DCT DeepFakeFusion-399K và adapter ONNX vẫn có thể chọn riêng để đối chiếu.
- **Phishing adapter:** nạp model `tfidf_full`, hỗ trợ chạy song song hai TF-IDF (`tfidf_full` + `tfidf_full_vn_6x` tăng trọng số tiếng Việt khi artifact có mặt và khớp SHA-256 trong `manifest.json`) cùng fallback `tfidf_url` từ `modulePhishing/bundle/`. Parser HTML và cấu hình model đi cùng bundle. Adapter kiểm tra SHA-256 của mọi model trước khi nạp.
- **Hợp nhất bằng chứng:** Full Scan ghép cờ Phishing cấp trang với kết quả Deepfake từng ảnh, CTA nhạy cảm và quan hệ DOM. `FusionEngine` chỉ điều phối trạng thái hai nhánh; quy tắc đồ thị nằm trong `services/media_relation.py`. Runtime không tạo điểm xác suất chung và không tải SigLIP2/CLIP.

## Hợp nhất bằng chứng Deepfake–Phishing đang triển khai

POST /api/v1/fusion/analyze chạy nhánh Deepfake và Phishing song song. FusionEngine chỉ tổng hợp trạng thái vận hành và giữ nguyên đầu ra của từng nhánh; nó không cộng điểm, không tạo điểm rủi ro chung. Sau đó services/media_relation.py ghép kết quả Deepfake của từng ảnh với cờ Phishing cấp trang, CTA và quan hệ DOM do Content Script gửi lên.

Với mỗi ảnh đã được phân tích, hệ thống tạo các nút trang, ảnh, ngữ cảnh quanh ảnh và hành động DOM; các cạnh lưu căn cứ như IMAGE_CONTEXT, DOM_RELATION, SHARED_SEMANTIC_CONTAINER và PAGE_CONTAINS_SENSITIVE_ACTION. Mức liên hệ là thứ bậc cấu trúc: liên kết ảnh–hành động trực tiếp là STRONG; cùng khối ngữ nghĩa là STRONG khi có ALT/FIGCAPTION, nếu không là MODERATE; cùng parent thông thường là WEAK; không trích xuất được cạnh là NONE.

Một quyết định STRUCTURAL_CONVERGENCE cần đồng thời có cờ Deepfake, cờ Phishing, CTA nhạy cảm và liên hệ STRONG. Liên hệ MODERATE hoặc WEAK trả REVIEW_RELATIONAL_SUPPORT; có tín hiệu hai nhánh nhưng không thấy CTA liên quan trả trạng thái hội tụ nhánh; các trường hợp còn lại phân biệt tín hiệu một nhánh với không hội tụ. Các trạng thái này là nhãn bằng chứng định tính, không phải xác suất và không khẳng định người trong ảnh thực sự chứng thực nội dung trang.

Notebook backend/notebooks/paired_deepfake_phishing_fusion_evaluation.ipynb dùng để đánh giá theo manifest trang–media đã gán nhãn: kiểm tra nhãn và nhóm, in EDA, so sánh baseline và ablation, tính metric cùng khoảng tin cậy theo nhóm, rồi phân tích lỗi. Notebook không huấn luyện bộ hợp nhất và không tạo metric khi chưa có dữ liệu gán nhãn hợp lệ. Template và hướng dẫn annotation nằm trong backend/data/.

## API hiện có

| Phương thức | Đường dẫn | Mục đích |
|---|---|---|
| GET | `/health` | Trạng thái nạp model và phiên bản adapter. |
| POST | `/api/v1/deepfake/session` | Mở phiên phân tích ảnh/video. |
| POST | `/api/v1/deepfake/analyze` | Phân tích tối đa 10 ảnh trong một yêu cầu. |
| POST | `/api/v1/deepfake/video/analyze` | Phân tích tối đa 10 frame từ đoạn video không quá 120 giây. |
| POST | `/api/v1/phishing/analyze` | Phân tích URL, HTML snapshot, text và thống kê DOM. |
| POST | `/api/v1/fusion/analyze` | Điều phối hai nhánh và trả đồ thị bằng chứng DOM; không tạo điểm xác suất chung. |

Phản hồi phân biệt `COMPLETED`, `PARTIAL`, `NO_DATA`, `MODEL_NOT_CONFIGURED`, `MODEL_ERROR`, `MOCK` và các trạng thái phiên. Client chỉ hiển thị nhãn khi model trả dự đoán hợp lệ; trạng thái thiếu hoặc lỗi không được xem là an toàn.

## Luồng Deepfake

1. Người dùng chọn ảnh hoặc video trong popup. Quét video giới hạn 10 thời điểm trong đoạn được chọn.
2. Với video HTML5 đang hiển thị, Content Script tua video và đọc pixel trực tiếp từ phần tử `<video>` bằng Canvas; popup không chuyển sang tab nguồn để chụp màn hình. CORS/DRM có thể chặn đọc pixel, và video nằm ngoài vùng nhìn thấy sẽ bị từ chối.
3. Nếu có ít hơn ba frame qua bộ lọc, popup trả `NO_DATA` và không gửi frame lên server.
4. Backend gọi RetinaFace trên frame ứng viên, giữ tối đa 10 mặt có hộp phát hiện lớn nhất, mở rộng mỗi hộp 30% rồi resize từng crop RGB về 380 × 380. Nếu có hơn 10 mặt, các mặt nhỏ hơn không được chấm; ảnh đông người chưa được đánh giá.
5. Adapter chấm riêng từng mặt (mặc định dùng `Dinov2Adapter` Keras, hoặc gọi ONNX/H5 khi bật cấu hình đối chiếu qua `DEEPFAKE_MODELS`). Điểm ảnh/frame là điểm cao nhất của các mặt. Score được đánh dấu chưa hiệu chuẩn cho miền web.
6. Kết quả kèm bbox, số mặt, điểm từng mặt, trạng thái, timestamp, thời gian xử lý và Grad-CAM theo từng mặt nếu tạo được.

Ảnh tĩnh hiện chưa qua YuNet; backend tự chạy RetinaFace cho mọi mặt phát hiện được. Iframe video được liệt kê theo metadata nhưng chưa có đường trích frame trong iframe.

Popup có thể bị đóng khi người dùng chuyển tiêu điểm. Vì vậy, thao tác bắt đầu quét mở tab extension riêng một lần trước khi gửi request. Khi lấy frame, popup gửi lệnh tới Content Script của tab nguồn; nó không cần kích hoạt tab trang để chụp màn hình. Kết quả từng ảnh được lưu theo tab nguồn và hiển thị trong bảng kết quả trên scanner; đóng tab scanner giữa chừng sẽ hủy phiên.

## Luồng Phishing

Extension gửi URL đã lọc cùng HTML snapshot tối đa 1 MB và các thống kê DOM. Snapshot bỏ script, thuộc tính sự kiện và giá trị input/textarea/select. Backend không truy cập URL và không thực thi JavaScript. Parser trong bundle tạo record theo đúng cấu hình training.

- HTML sử dụng được: `tfidf_full.joblib`, calibrator và threshold `0.7213946910323263`.
- HTML thiếu hoặc không dùng được: `tfidf_url.joblib`, calibrator và threshold `0.8434556234776395`.
- Calibration được khớp theo cohort nguồn của bundle; không đại diện cho prevalence trên lưu lượng web.
- Giải thích là đóng góp tuyến tính ở thang logit thô. Đây không phải xác suất độc lập của từng feature.

Heuristic chạy tách khỏi model. Các dấu hiệu URL hình thái và từ khóa có trọng số thấp, với tổng tối đa lần lượt 15 và 12 điểm. URL được đối chiếu với snapshot OpenPhish Community cục bộ còn mới bằng hostname, đường dẫn và query chính xác; scheme và fragment được bỏ qua. Không có matching gần đúng theo domain vì shared hosting có thể chứa cả trang hợp lệ lẫn độc hại. Hit mặc định có trọng số 100 trong thang heuristic riêng; có thể cấu hình qua `PHISHING_RULE_POINTS`. Snapshot được tải thủ công bằng `backend/scripts/update_phishing_feed.py`, bị loại khỏi Git và tự ngừng sử dụng khi quá 36 giờ. Backend chỉ đọc file cục bộ, không gửi URL cần phân tích tới nguồn feed và không truy cập đích URL. Một số giá trị query nhạy cảm được lọc trước khi URL tới backend, nên hit cần đúng giá trị đó có thể không khớp.

## Dữ liệu và quyền riêng tư

- Mặc định endpoint là `http://localhost:8000`. Nếu người dùng cấu hình endpoint từ xa, popup hỏi xác nhận trước khi gửi trang hoặc media.
- Collector không đọc cookie hoặc giá trị người dùng nhập. URL loại user info và fragment; các giá trị query có khóa nhạy cảm bị thay thế.
- Không có chế độ tự quét và gửi dữ liệu ngay khi mở trang. Người dùng chọn chức năng và kích hoạt lượt quét.
- Phân tích ảnh/video phụ thuộc nội dung đang hiển thị. Video HTML5 được đọc qua Canvas trong trang; DRM/CORS, iframe cross-origin hoặc video chưa tải có thể khiến frame không lấy được.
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

Bộ test hiện có 45 ca, gồm unit test URL/heuristic/XAI/Fusion, dual TF-IDF (`tfidf_full` + `tfidf_full_vn_6x` + `tfidf_url` fallback), guard thuộc tính `alt` rỗng/giữ chỗ trong `media_relation.py`, hợp đồng adapter DINOv2, API test bằng adapter giả, kiểm tra nhiều khuôn mặt, manifest/asset và VM sandbox (`selectImagesForScan`, banner, badge) của extension, cùng smoke test ONNX và bundle Phishing thực. Test adapter DINOv2 dùng model giả; việc nạp checkpoint DINO thật, kiểm tra đầu ra `[1, 1]` và tạo Grad-CAM trên tensor zero được thực hiện riêng để xác nhận đường runtime, không đo độ chính xác. Test model kiểm tra khả năng nạp, shape/score và route được chọn; chúng không đánh giá nhãn dự đoán. Chi tiết và lệnh tái lập được ghi trong [TESTING.md](../TESTING.md).

Trong smoke test artifact Phishing, HTML fixture rút gọn cho `example.org` nhận `PHISHING` 93,73/100. Do đầu vào là HTML minh họa tối giản chứ không phải snapshot đầy đủ của trang, không thể dùng một trường hợp này để kết luận về độ chính xác. Cần thêm test bằng snapshot có nhãn để đánh giá false positive.

Kiểm tra file tham chiếu trong popup phát hiện script ONNX Runtime Web trước đây trỏ tương đối nhầm vào `popup/vendor/`; đường dẫn đã được sửa thành `../vendor/ort/ort.min.js` và có regression test để tránh lỗi quay lại.
