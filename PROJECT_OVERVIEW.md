# Tổng quan tiện ích phát hiện Deepfake và lừa đảo trên web

Tài liệu này mô tả trạng thái mã nguồn và model hiện có trong repository. Nó tách phần đã được nối vào ứng dụng khỏi các mục tiêu còn cần đo trên trình duyệt và thiết bị triển khai.

## Trạng thái hiện tại

| Thành phần | Cấu hình đang dùng | Giới hạn cần giữ rõ |
|---|---|---|
| Deepfake | Model Xception + block-DCT seed 42 chạy bằng ONNX Runtime; crop RGB 380 × 380; lấy đầu ra `fused` | Checkpoint được chọn theo FF++ validation, chưa có ngưỡng hiệu chuẩn cho dữ liệu web. Ngưỡng 0,5 chỉ là tạm thời. H5 chỉ được dùng để xuất ONNX và dựng Grad-CAM tham chiếu. |
| Phát hiện mặt | YuNet ONNX Runtime Web sàng lọc frame video ở client; RetinaFace ONNX Runtime chấm riêng tối đa 10 mặt có hộp phát hiện lớn nhất trong ảnh/frame và tạo crop với margin 30% | Điểm ảnh lấy điểm cao nhất trong các mặt đã chấm. Trên 10 mặt thì mặt nhỏ hơn có thể bị bỏ qua; ảnh đám đông chưa được đánh giá. Thời gian dưới 25 ms/frame là mục tiêu, chưa phải kết quả đo. Ảnh tĩnh hiện đi thẳng tới backend. |
| Phishing | `tfidf_full.joblib`; `tfidf_url.joblib` làm dự phòng khi thiếu HTML; heuristic đối chiếu chính xác với snapshot OpenPhish Community còn mới | Điểm heuristic tách khỏi model. Feed cũ hơn 36 giờ bị bỏ qua; không match không đồng nghĩa an toàn. Xác suất model gắn với cohort nguồn của bundle. |
| XAI | Grad-CAM trên crop từng mặt cho đầu ra Deepfake; đóng góp đặc trưng tuyến tính cho Phishing | Grad-CAM được dựng từ graph Keras của checkpoint H5 nếu khả dụng; ONNX vẫn trả điểm. Bản đồ nhiệt và đóng góp cho biết liên hệ với điểm model, không chứng minh quan hệ nhân quả. `MOCK` là trạng thái giả lập riêng. |
| Hợp nhất hai nhánh | API giữ riêng kết quả Phishing và Deepfake; `FUSION_STRATEGY=disabled` | Chưa có tập kiểm định ghép cặp đủ để hiệu chuẩn một điểm rủi ro chung. |
| Kiểm thử | Lần chạy gần nhất có 42 test tự động; 7 trang công khai đã qua smoke test Phishing trên Brave | Lần chạy 42 test diễn ra trước khi thêm feed công khai và chỉnh trọng số heuristic; chưa chạy lại sau các thay đổi đó. Smoke test trang cũng là kết quả cũ. Chưa có benchmark trên 100 trang, 50 video. Chi tiết tại [TESTING.md](TESTING.md). |

## Luồng xử lý

1. Người dùng mở popup và chọn chức năng quét. Không có chế độ tự động gửi nội dung khi mở trang.
2. Content script lấy văn bản đang hiển thị, thống kê DOM và danh sách media. `MutationObserver` cập nhật danh sách khi trang thêm hoặc đổi thẻ media.
3. Với phishing, popup lọc HTML và URL trước khi gửi. API từ xa cần xác nhận của người dùng; collector không lấy giá trị trường nhập hoặc cookie.
4. Với video, extension chụp 10 thời điểm trong đoạn người dùng chọn, cắt vùng đang hiển thị bằng Canvas API rồi chạy YuNet. Chỉ frame có khuôn mặt được giữ lại; cần ít nhất ba frame mới gửi backend.
5. Backend dùng RetinaFace ONNX tìm tối đa 10 khuôn mặt có hộp phát hiện lớn nhất, mở rộng từng hộp 30%, tạo crop 380 × 380 và chạy classifier Xception + DCT riêng cho từng mặt. Điểm ảnh là điểm cao nhất trong các mặt đã chấm. Nếu phát hiện hơn 10 mặt, mặt nhỏ hơn có thể không được chấm; chưa có đánh giá riêng cho ảnh đám đông. Không tìm thấy mặt hoặc model lỗi sẽ trả trạng thái riêng, không được đổi thành nhãn thật.
6. Adapter phishing dùng parser và cấu hình đặc trưng được đóng gói cùng model. Khi HTML thiếu hoặc không dùng được, adapter dùng model URL dự phòng với ngưỡng riêng.
7. Heuristic giảm trọng số dấu hiệu yếu, giới hạn nhóm URL ở 15 và nhóm từ khóa ở 12 điểm. Snapshot OpenPhish Community chỉ tạo hit khi hostname, đường dẫn và tham số khớp chính xác; scheme và fragment được bỏ qua. Hit mặc định nhận 100 điểm heuristic riêng (có thể cấu hình), không sửa điểm phân loại từ model.
8. Popup hiển thị kết quả, trạng thái và bằng chứng của từng nhánh. Không cộng điểm Deepfake với Phishing.

## Tài sản model và vị trí

```text
moduleDeepfake/weights/xception_frequency_v2_selected.weights.h5
moduleDeepfake/weights/xception_frequency_v2_selected.onnx
moduleDeepfake/weights/selected_weights_provenance.json
moduleDeepfake/frequency_model.py
modulePhishing/bundle/runtime.json
modulePhishing/bundle/manifest.json
modulePhishing/bundle/models/tfidf_full.joblib
modulePhishing/bundle/models/tfidf_url.joblib
```

Checkpoint Deepfake được trích từ `archive.zip`, dung lượng 87.356.952 byte, SHA-256 `28201f584e5c14ae386b0d5cb40678e4765cc54deed8759b97ab1422ac9d1171`. Metadata ghi epoch được chọn là 8 và ROC-AUC validation video-level là 0,874744. Artifact ONNX được xuất từ checkpoint và đã qua kiểm tra parity với graph Keras. Model phishing có ngưỡng từ runtime bundle: 0,7213947 cho `tfidf_full` và 0,8434556 cho đường URL dự phòng; các giá trị này gắn với calibration của bundle.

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
- Chỉ thiết kế lại fusion sau khi có dữ liệu trang ghép cặp, phép hiệu chuẩn và kiểm định độc lập.
