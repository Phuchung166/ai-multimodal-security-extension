# Hợp nhất bằng đồ thị bằng chứng DOM cho Deepfake–Phishing

## 1. Mục tiêu và phạm vi

Phương pháp kết hợp đầu ra của hai detector sẵn có: DINOv2 đánh giá ảnh khuôn mặt và detector Phishing đánh giá trang. Một đồ thị bằng chứng nhẹ được dựng từ các quan hệ DOM giữa ảnh, caption/alt hoặc văn bản gần ảnh, và hành động trên trang. Quy tắc phân cấp dùng cấu trúc đó để phân biệt hội tụ mạnh, tín hiệu cần xem xét và trường hợp hai nhánh chỉ đồng xuất hiện.

Phương pháp không huấn luyện backbone hoặc mô hình fusion. Điểm Deepfake hiện chưa hiệu chuẩn, điểm Phishing có thể đã hiệu chuẩn; vì vậy không cộng, nhân hoặc lấy min hai điểm để tạo điểm rủi ro chung.

## 2. Đồ thị bằng chứng

Mỗi ảnh tạo một đồ thị cục bộ với các nút: trang, ảnh, nguồn ngữ cảnh gắn với ảnh, hành động DOM và cờ của hai detector. Cạnh có kiểu và lưu căn cứ quan sát được:

| Cạnh | Căn cứ | Ý nghĩa giới hạn |
|---|---|---|
| `IMAGE_CONTEXT` | `figcaption`, `alt`, hoặc văn bản gần ảnh | Ghi lại nguồn ngữ cảnh; không xác nhận câu chữ đúng với nội dung ảnh |
| `DOM_RELATION` | Ảnh nằm trong liên kết/nút, cùng semantic container, cùng parent hoặc không có liên hệ | Mô tả quan hệ cây DOM |
| `SHARED_SEMANTIC_CONTAINER` | Ngữ cảnh và CTA cùng `figure` hoặc list item (`li`/`role=listitem`) | Là proxy liên kết cục bộ, không phải phân tích ngữ nghĩa; không dùng `article` rộng vì có thể gom CTA không liên quan |
| `PAGE_CONTAINS_SENSITIVE_ACTION` | CTA khớp nhóm từ khóa đăng nhập, xác minh, thanh toán hoặc chuyển tiền | Cờ heuristic về hành động nhạy cảm |

Mức quan hệ là thứ bậc cấu trúc, không phải confidence:

- **STRONG:** ảnh được bọc trực tiếp trong anchor/button; hoặc ảnh và CTA cùng semantic container có caption/alt gắn với ảnh.
- **MODERATE:** ảnh và CTA cùng semantic container nhưng không có caption/alt gắn trực tiếp.
- **WEAK:** ảnh và CTA chỉ cùng parent thông thường.
- **NONE:** không tìm được quan hệ DOM hoặc không trích xuất được CTA.

## 3. Quy tắc quyết định

Gọi `D_i` là cờ Deepfake của ảnh, `P_w` là cờ Phishing của trang, `S_i` là cờ CTA nhạy cảm và `G_i` là mức quan hệ DOM. Quy tắc trả về nhãn phân loại:

1. `STRUCTURAL_CONVERGENCE`: `D_i = 1`, `P_w = 1`, `S_i = 1` và `G_i = STRONG`.
2. `REVIEW_RELATIONAL_SUPPORT`: `D_i = 1`, `P_w = 1`, `S_i = 1` và `G_i` là `MODERATE` hoặc `WEAK`.
3. `BRANCH_CONVERGENCE_NO_LINKED_ACTION`: cả hai nhánh báo động nhưng không có CTA nhạy cảm hoặc không có đường DOM đủ điều kiện.
4. `SINGLE_MODALITY_SIGNAL` hoặc `NO_CONVERGING_EVIDENCE`: chỉ một nhánh có tín hiệu hoặc không nhánh nào có tín hiệu.

Đây là quy tắc phân cấp giải thích được, không phải xác suất. Mức STRONG xác nhận quan hệ cấu trúc theo rulebook, không xác nhận rằng người trong ảnh thật sự chứng thực cho lời mời hay sản phẩm. Tác vụ không cần SigLIP2; thêm image–text encoder chỉ hợp lý nếu mở một thí nghiệm claim–image riêng có nhãn phù hợp.

## 4. Đối chiếu nghiên cứu và phạm vi đóng góp

Nghiên cứu phát hiện Phishing đã kết hợp URL với đồ thị DOM bằng GCN/Transformer; KnowPhish kết hợp bằng chứng logo và văn bản HTML để suy ra thương hiệu đích; các hệ thống khác dùng ảnh chụp và cấu trúc trang. Vì vậy đồ án không tuyên bố tạo ra kiến trúc fusion đa phương thức đầu tiên. Đóng góp được giới hạn ở một lớp bằng chứng quan hệ nhẹ nối đầu ra Deepfake cấp ảnh với đầu ra Phishing cấp trang, có các mức quan hệ, vết giải thích và trạng thái xem xét khi căn cứ DOM yếu. [Yoon và cộng sự, Electronics 2024](https://www.mdpi.com/2079-9292/13/16/3344), [KnowPhish, USENIX Security 2024](https://arxiv.org/abs/2403.02253), [Yoon và cộng sự, Journal of KIISE 2025](https://jok.kiise.or.kr/pub-reader/1862).

## 5. Kế hoạch đánh giá

### Nhãn tham chiếu

Mỗi hàng biểu diễn một ảnh trong snapshot trang. Hai người gán độc lập năm nhãn: trang credential/payment phishing; ảnh có khuôn mặt bị thao tác/tổng hợp; ảnh gắn với claim; claim nối tới CTA; CTA nhạy cảm. `relation_label` là AND của năm điều kiện sau adjudication. Nhãn chuẩn không được đưa vào runtime graph.

### Baseline và ablation

- Deepfake-only và Phishing-only.
- AND hai cờ detector, không dùng quan hệ DOM.
- ON-4C cũ: AND hai detector + cờ cùng container + CTA nhạy cảm.
- Phương pháp mới với đồ thị và các mức STRONG/MODERATE/WEAK.
- Ablation lần lượt bỏ nguồn caption/alt, loại cạnh semantic-container, hoặc bỏ CTA gate.

### Phép đo

Vì quyết định fusion là phân loại rời rạc, báo confusion matrix, precision, recall, F1, specificity, FPR, balanced accuracy, MCC và CI theo group. Báo thêm số cảnh báo AND bị loại, trong đó bao nhiêu là false alert và bao nhiêu là positive strict bị bỏ lỡ. AUC/AP chỉ tính riêng trên điểm của mỗi detector theo nhãn nhánh; không tính AUC cho nhãn fusion nhị phân và không gọi các cờ quan hệ là xác suất.

Tách development/test theo domain, campaign, source và hash trước khi xem kết quả test. Bootstrap theo group trang/campaign. Báo đồng thuận trước adjudication bằng percent agreement và Cohen's kappa. Ablation được so sánh trên cùng các trang test.

## 6. Trạng thái dữ liệu và kết luận hiện có

Trong workspace hiện chưa có `backend/data/fusion_relation_annotations.csv`. Bộ ghép có kiểm soát Phish360 + HiDF kết hợp nguồn trang và ảnh độc lập, không chứng minh ảnh xuất hiện trên trang hay nối tới CTA; do đó không dùng làm test quan hệ. ScamWeb và casebook chỉ cung cấp ứng viên để sàng lọc, không tự cung cấp nhãn Deepfake–claim–CTA.

Code runtime hiện dựng đồ thị DOM và trả nhãn theo quy tắc ở Mục 3. Tuy nhiên chưa có metric paired đã adjudicate để kết luận phương pháp giảm false alert hay giữ recall tốt hơn ON-4C cũ. Không ghi nhận kết quả định lượng cho tới khi tập test quan hệ được gán nhãn và chạy qua notebook.
