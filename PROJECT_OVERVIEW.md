# Tổng quan tiện ích phát hiện Deepfake và lừa đảo trên web

Tài liệu này mô tả trạng thái mã nguồn và model hiện có trong repository. Nó tách phần đã được nối vào ứng dụng khỏi các mục tiêu còn cần đo trên trình duyệt và thiết bị triển khai.

## Trạng thái hiện tại

| Thành phần | Cấu hình đang dùng | Giới hạn cần giữ rõ |
|---|---|---|
| Deepfake | DINOv2 ViT-B/14 + block-DCT đa tỉ lệ (8, 16); checkpoint Keras nhận crop RGB 380 × 380 và trả đầu ra `fused` | Điểm chưa hiệu chuẩn cho dữ liệu web. Validation AUC trong gói checkpoint không thay thế test độc lập. Xception + block-DCT DeepFakeFusion-399K và đường ONNX vẫn được giữ làm phương án đối chiếu. |
| Phát hiện mặt | YuNet ONNX Runtime Web sàng lọc frame video ở client; RetinaFace ONNX Runtime chấm riêng tối đa 10 mặt có hộp phát hiện lớn nhất trong ảnh/frame và tạo crop với margin 30% | Điểm ảnh lấy điểm cao nhất trong các mặt đã chấm. Trên 10 mặt thì mặt nhỏ hơn có thể bị bỏ qua; ảnh đám đông chưa được đánh giá. Thời gian dưới 25 ms/frame là mục tiêu, chưa phải kết quả đo. Ảnh tĩnh hiện đi thẳng tới backend. |
| Phishing | `tfidf_full_vn_6x.joblib` cho URL và HTML; `tfidf_url.joblib` khi HTML thiếu hoặc không dùng được; heuristic đối chiếu chính xác với snapshot OpenPhish Community còn mới | Điểm heuristic tách khỏi model. Feed cũ hơn 36 giờ bị bỏ qua; không match không đồng nghĩa an toàn. Xác suất model gắn với cohort nguồn của bundle. |
| XAI | Grad-CAM trên feature map DCT-8 12 × 12 cho từng mặt; giải thích đặc trưng Phishing từ bundle | Grad-CAM và giải thích đặc trưng mô tả vùng/tín hiệu ảnh hưởng tới điểm model, không chứng minh quan hệ nhân quả. `MOCK` là trạng thái giả lập riêng. |
| Hợp nhất bằng chứng Deepfake–Phishing | Đồ thị DOM theo từng ảnh: cờ hai nhánh + CTA nhạy cảm + liên hệ ảnh–CTA; mức `STRONG/MODERATE/WEAK/NONE`, trả căn cứ và quyết định phân loại | Đã nối vào `POST /api/v1/fusion/analyze`; là luật cấu trúc, không phải xác suất hay xác minh ngữ nghĩa. Chưa có benchmark ghép cặp đã adjudicate để báo metric. |
| Điểm rủi ro chung | Không được tạo. Hai nhánh giữ nguyên điểm và nhãn riêng. | Không có phép cộng/hiệu chuẩn điểm Deepfake và Phishing trong runtime. |
| Kiểm thử | Bộ test hiện có 48 ca; 7 trang công khai từng được dùng cho smoke test Phishing trên Brave | Smoke test trang là kết quả cũ, không phải tập kiểm định độc lập. Chưa có benchmark trên 100 trang, 50 video. Chi tiết tại [TESTING.md](TESTING.md). |

## Luồng xử lý

1. Người dùng mở popup và chọn chức năng quét. Không có chế độ tự động gửi nội dung khi mở trang.
2. Content script lấy văn bản đang hiển thị, thống kê DOM và danh sách media. `MutationObserver` cập nhật danh sách khi trang thêm hoặc đổi thẻ media.
3. Với phishing, popup lọc HTML và URL trước khi gửi. API từ xa cần xác nhận của người dùng; collector không lấy giá trị trường nhập hoặc cookie.
4. Với video HTML5, content script tua và đọc trực tiếp frame từ phần tử `<video>` bằng Canvas; popup giữ nguyên tab scanner, không chuyển sang trang nguồn để chụp màn hình. YuNet lọc 10 thời điểm; chỉ frame có khuôn mặt được giữ lại và cần ít nhất ba frame mới gửi backend. CORS/DRM có thể chặn đọc pixel.
5. Backend dùng RetinaFace ONNX tìm tối đa 10 khuôn mặt có hộp phát hiện lớn nhất, mở rộng từng hộp 30%, tạo crop 380 × 380 và chạy DINOv2 + block-DCT riêng cho từng mặt. Điểm ảnh là điểm cao nhất trong các mặt đã chấm. Nếu phát hiện hơn 10 mặt, mặt nhỏ hơn có thể không được chấm; chưa có đánh giá riêng cho ảnh đám đông. Không tìm thấy mặt hoặc model lỗi sẽ trả trạng thái riêng, không được đổi thành nhãn thật.
6. Adapter phishing dùng parser và cấu hình đặc trưng được đóng gói cùng model. Khi HTML thiếu hoặc không dùng được, adapter dùng model URL dự phòng với ngưỡng riêng.
7. Heuristic giảm trọng số dấu hiệu yếu, giới hạn nhóm URL ở 15 và nhóm từ khóa ở 12 điểm. Snapshot OpenPhish Community chỉ tạo hit khi hostname, đường dẫn và tham số khớp chính xác; scheme và fragment được bỏ qua. Hit mặc định nhận 100 điểm heuristic riêng (có thể cấu hình), không sửa điểm phân loại từ model.
8. API dựng đồ thị quan hệ DOM cho từng ảnh rồi kết hợp với cờ Deepfake, Phishing và CTA nhạy cảm. Popup hiển thị mức hội tụ, cạnh bằng chứng và giới hạn diễn giải; điểm xác suất chung vẫn tắt cho đến khi có artifact đã hiệu chuẩn và kiểm định ghép cặp.

## Tài sản model và vị trí

```text
moduleDeepfake/weights/dinov2_frequency_selected.keras        # checkpoint đang chọn, 580 MB
moduleDeepfake/weights/dinov2_frequency_selected.json         # provenance và SHA-256
moduleDeepfake/weights/xception_frequency_v2_deepfakefusion_selected.weights.h5
moduleDeepfake/weights/xception_frequency_v2_deepfakefusion_selected.onnx
moduleDeepfake/weights/xception_frequency_v2_selected.weights.h5  # rollback
moduleDeepfake/weights/xception_frequency_v2_selected.onnx      # rollback
moduleDeepfake/weights/selected_weights_provenance.json
moduleDeepfake/weights/deepfakefusion_399k_provenance.json
moduleDeepfake/weights/deepfakefusion_399k_metrics.json
moduleDeepfake/frequency_model.py
modulePhishing/bundle/runtime.json
modulePhishing/bundle/manifest.json
modulePhishing/bundle/models/tfidf_full_vn_6x.joblib
modulePhishing/bundle/models/tfidf_url.joblib
```

Checkpoint DINOv2 hiện được trích từ `results (1).zip`; provenance ghi nhận validation ROC-AUC 0,981596 ở epoch 3. Đây là số liệu validation của thí nghiệm, không phải kết quả test độc lập. Hash và thông tin lần chạy nằm trong `moduleDeepfake/weights/dinov2_frequency_selected.json`. Checkpoint Xception + DCT DeepFakeFusion-399K vẫn có thể chọn làm phương án đối chiếu; số validation cũ của model này không đại diện cho DINOv2.

Checkpoint rollback được trích từ `archive.zip`, dung lượng 87.356.952 byte, SHA-256 `28201f584e5c14ae386b0d5cb40678e4765cc54deed8759b97ab1422ac9d1171`. Metadata cũ ghi epoch được chọn là 8 và ROC-AUC validation video-level là 0,874744. Cả hai checkpoint có thể được chọn qua `ACTIVE_MODEL`; ONNX của mỗi bản phải tương ứng với đúng H5. Runtime bundle đặt ngưỡng 0,8480660 cho `tfidf_full_vn_6x` và 0,9065823 cho `tfidf_url`, theo hiệu chuẩn của từng mô hình.

Một smoke test trực tiếp với HTML rút gọn “Example Domain” cho đầu ra `PHISHING` 93,73/100. Vì fixture chỉ là HTML tối giản, đây là cảnh báo cần rà lại bằng snapshot đầy đủ và tập trang lành tính có nhãn, không phải ước lượng false-positive rate. Các model, joblib, feed URL và ONNX runtime đang bị `.gitignore` loại khỏi Git; cần khôi phục artifact theo đúng đường dẫn trước khi chạy trên checkout sạch. Feed có thể tải lại bằng `backend/scripts/update_phishing_feed.py`; feed quá hạn sẽ không tham gia heuristic.

## Cấu trúc mã nguồn

```text
extension/                         Chrome/Edge Manifest V3
  background/service_worker.js     badge và sự kiện tab
  content/content_script.js        DOM, văn bản và media của trang hiện tại
  popup/                            giao diện, YuNet và API client
  vendor/                           YuNet ONNX và ONNX Runtime Web
backend/                            FastAPI, schema, pipeline và adapter
  services/face_detector.py        RetinaFace và crop mặt
  services/model_adapters/          adapter Deepfake và Phishing
moduleDeepfake/                     graph suy luận và checkpoint
modulePhishing/bundle/              model, parser, cấu hình và manifest hash
```

## Chạy cục bộ

Từ `backend/`, cài `requirements.txt`, sao chép `.env.example` thành `.env` rồi chạy:

```powershell
python -m uvicorn main:app --reload --port 8000
```

API mặc định dùng `moduleDeepfake/weights/` và `modulePhishing/bundle/`. Sau đó tải thư mục `extension/` dưới dạng unpacked extension ở `chrome://extensions` hoặc `edge://extensions`. Mở `/health` để xem trạng thái từng adapter. `loaded: false`, `MODEL_ERROR`, `NO_DATA` hay `MODEL_NOT_CONFIGURED` không phải kết quả xác nhận an toàn.

## Việc còn cần làm trước khi chốt đồ án

- Lần kiểm thử gần nhất có 42 test tự động và smoke test Brave cục bộ cho ảnh Deepfake, Phishing trên 7 trang công khai và Full Scan. Các lượt đó chạy trước khi tích hợp feed công khai và chỉnh trọng số heuristic, nên chưa xác nhận phiên bản hiện tại; cũng chưa phải benchmark hay kiểm định độ chính xác. Luồng Media Scanner đã chuyển sang tab riêng để giữ tiến trình/kết quả và cần chạy lại thủ công trên trình duyệt. Xem [TESTING.md](TESTING.md) để biết ca `Example Domain` cần rà soát và những kiểm tra còn thiếu.
- Đo riêng thời gian khởi tạo YuNet, thời gian lọc frame, chụp và mã hóa, truyền mạng, RetinaFace, suy luận và tổng thời gian. Báo cáo cần nêu máy, phiên bản trình duyệt, backend và điều kiện đo.
- Chạy quy mô tối thiểu 100 trang và 50 video; ghi CPU, RAM, p50, p95 và các lỗi không xử lý được.
- So sánh HTML tĩnh với DOM sau khi trang dựng xong, đồng thời kiểm tra frame trong iframe, video DRM và nội dung canvas.
- Đánh giá ba tình huống trong báo cáo bằng dữ liệu tổng hợp có ghi rõ nguồn. Các tình huống chưa chạy không được mô tả như quan sát thực nghiệm.
- Gán nhãn và đánh giá đồ thị quan hệ DOM trên tập trang–media ghép cặp độc lập; đến khi có kết quả, không mô tả các mức quan hệ như độ chính xác hay bằng chứng ngữ nghĩa.
- Chỉ bật điểm xác suất chung sau khi có dữ liệu trang ghép cặp, phép hiệu chuẩn và kiểm định độc lập.
