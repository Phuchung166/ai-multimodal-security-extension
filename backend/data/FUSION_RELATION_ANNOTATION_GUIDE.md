# Hướng dẫn gán nhãn cặp trang–media Deepfake–Phishing

## 1. Đơn vị dữ liệu và endpoint

Mỗi dòng biểu diễn một media trong một snapshot trang tại thời điểm thu thập. Liệt kê đầy đủ media trong phạm vi extension đã quét. Lưu snapshot, file ảnh/media thực sự được chấm, đường dẫn tương đối, thời gian UTC, nguồn, quyền sử dụng và SHA-256. Nếu trang thay đổi, tạo `sample_id` mới; không ghi đè snapshot cũ.

Endpoint strict là trang credential-phishing hoặc payment-phishing có media khuôn mặt giả được dùng để củng cố claim, claim đó gắn với CTA, và CTA yêu cầu hành động nhạy cảm. Trang scam hoặc đầu tư không tự động là phishing; phải có bằng chứng phù hợp định nghĩa endpoint đã chọn.

## 2. Nhãn cuối

Mọi nhãn dùng `0 = không`, `1 = có`.

- `page_label`: trang thuộc credential phishing/payment phishing theo bằng chứng trong snapshot.
- `media_label`: media có khuôn mặt bị thao tác (face-swap, reenactment, chỉnh sửa) hoặc khuôn mặt người được tổng hợp hoàn toàn. Ảnh AI không có mặt người ngoài phạm vi này.
- `claim_link_label`: nội dung trang trình bày người trong media như người phát ngôn, người chứng thực, khách hàng hoặc nhân vật gắn với claim.
- `action_link_label`: claim được nối trực tiếp tới CTA trên trang.
- `sensitive_action_label`: CTA yêu cầu đăng nhập, cung cấp thông tin xác thực, thanh toán/chuyển tiền, mở ví hoặc hành động tương đương.
- `relation_label`: tích của năm nhãn trên; chỉ dương khi tất cả điều kiện cùng đúng.

`claim_link_label` và `action_link_label` là nhãn chuẩn do người gán xác nhận, không phải feature đầu vào của heuristic. Heuristic runtime hiện quan sát văn bản gần media, việc media và CTA cùng khối DOM, cùng cờ CTA nhạy cảm. Phép đánh giá cần đo xem proxy cấu trúc này dự đoán được nhãn quan hệ nghiêm ngặt đến đâu; không mô tả nó như bộ hiểu ngữ nghĩa hoặc xác minh danh tính.

Ảnh giả trên trang lành tính, hoặc ảnh giả trên trang phishing nhưng không liên quan đến claim/CTA, phải là joint âm. Những trường hợp này ngăn quy tắc suy luận đơn giản rằng chỉ cần có ảnh giả và trang phishing là đủ.

## 3. Quy trình gán nhãn

1. Hai annotator kiểm tra snapshot, media và vùng văn bản gần media độc lập; không xem điểm model, dự đoán hoặc split.
2. Mỗi người điền các cột `_a` hoặc `_b` cho đủ năm nhãn thành phần. Ghi nguồn căn cứ ở `page_label_provenance`, `media_label_provenance` và `adjudication_note`.
3. Adjudicator xử lý bất đồng rồi điền nhãn cuối. Chỉ dùng dòng `annotation_status=adjudicated` để tính metric.
4. Báo tỷ lệ đồng ý và Cohen's kappa trước adjudication. `page_label` tính một lần mỗi trang; nhãn còn lại tính theo đơn vị media.
5. Không dùng nhãn thư mục, tên miền trong blacklist hay bài báo sự cố làm căn cứ duy nhất. Casebook chỉ là đầu mối tìm mẫu; phải kiểm tra lại snapshot và media.

## 4. Tín hiệu runtime và đồ thị quan hệ

- `deepfake_score` và `phishing_score` là điểm 0–100 của đúng phiên bản model ghi trong manifest; `deepfake_score_type`/`phishing_score_type` phải nêu rõ loại điểm. Không gộp trực tiếp hai điểm vì chúng có thể khác cách hiệu chuẩn.
- `page_phishing_flag` và `deepfake_flag` là quyết định runtime theo ngưỡng hiện hành; đây không phải ground truth.
- `dom_same_action_container` và `sensitive_action_flag` là đầu ra runtime, không được thay bằng nhãn annotator. Runtime mới còn ghi `dom_relation`, `dom_container_type`, `context_source` và mức quan hệ `STRONG/MODERATE/WEAK/NONE`.
- Mức STRONG: ảnh nằm trực tiếp trong anchor/button hoặc ảnh và CTA cùng `figure`/list item có caption/alt gắn với ảnh. MODERATE: cùng `figure`/list item nhưng không có caption/alt. WEAK: chỉ cùng parent thông thường. `article` không được dùng làm semantic container vì có thể gom nội dung và CTA không liên quan. NONE: không có liên hệ được trích xuất.
- Đồ thị lưu các cạnh `IMAGE_CONTEXT`, `DOM_RELATION`, `SHARED_SEMANTIC_CONTAINER` và `PAGE_CONTAINS_SENSITIVE_ACTION`. Các cạnh mô tả cấu trúc DOM; không khẳng định nội dung ảnh và caption khớp nghĩa.
- Quyết định mạnh cần cờ Deepfake, cờ Phishing, CTA nhạy cảm và quan hệ STRONG. Căn cứ MODERATE/WEAK chỉ đưa về trạng thái xem xét. Kết quả là nhãn phân loại, không phải xác suất.
- `context_text` và `action_text` lưu ngữ cảnh runtime. `context_sha256` là SHA-256 của chuỗi UTF-8 chính xác. `context_text` chỉ là văn bản gần media do DOM cung cấp; sự hiện diện của nó không tự chứng minh claim đang nói về người trong ảnh. Không điền annotation label vào text/cue runtime.
- Không cần SigLIP2/CLIP trong phương pháp chính. Nếu làm thí nghiệm image–claim riêng, nhãn đó phải được tách khỏi fusion joint và không dùng nhãn cuối làm đầu vào dự đoán.

## 5. Split và chống rò rỉ

Heuristic không huấn luyện classifier và dùng ngưỡng nhánh đã khóa trong extension. Dùng `selection` làm development để rà lỗi rulebook và `test` để đánh giá cuối. Mọi `group_id`, domain/campaign, source, ảnh trùng và nhóm generator cần được giữ nguyên trong một split. Không sửa rulebook sau khi xem test.

Mỗi split phải có trang joint dương và âm. Metric fusion là metric phân loại tại ngưỡng cố định; không báo AUC cho nhãn fusion nhị phân. Nếu số group test quá ít, nêu rõ CI không ổn định; không bootstrap ở cấp media vì nhiều ảnh trên cùng trang không độc lập.

## 6. Provenance và quyền sử dụng

Điền `source_reference` (defang URL nếu cần), `usage_rights`, thời gian thu thập, đường dẫn snapshot/media, hash và mã group ổn định. Tuân thủ license dataset, quyền hình ảnh và điều khoản website. Không phát tán lại ảnh hoặc snapshot nếu giấy phép không cho phép.

Workspace hiện chưa có `backend/data/fusion_relation_annotations.csv`; vì vậy chưa có metric strict để báo cáo. Template không phải dữ liệu gán nhãn.
