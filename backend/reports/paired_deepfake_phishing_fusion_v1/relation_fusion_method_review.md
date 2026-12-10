# Review phương pháp hợp nhất Deepfake–Phishing

## Phạm vi

Runtime giữ nguyên hai detector hiện có: DINOv2 cho ảnh và mô hình/rule Phishing cho trang. Không thêm backbone, không fine-tune model và không dùng SigLIP2/CLIP trong luồng fusion.

## Phương pháp đã nối vào Full Scan

Content Script lấy theo từng ảnh: `context_text`, `context_source`, `action_text`, `dom_relation` và `dom_container_type`. Backend ghép dữ liệu DOM đó với kết quả Deepfake của đúng `media_id`, cờ Phishing cấp trang và cờ CTA nhạy cảm. Kết quả trả về gồm các nút/cạnh giải thích được và một mức phân loại:

- `STRUCTURAL_CONVERGENCE`: hai nhánh cùng có tín hiệu, có CTA nhạy cảm và quan hệ DOM mạnh.
- `REVIEW_RELATIONAL_SUPPORT`: hai nhánh cùng có tín hiệu, CTA nhạy cảm hiện diện nhưng liên hệ ảnh–CTA chỉ ở mức vừa/yếu.
- `BRANCH_CONVERGENCE`: hai nhánh cùng có tín hiệu nhưng không có đường DOM đủ để nối ảnh với CTA.
- `SINGLE_MODALITY_SIGNAL` hoặc `NO_CONVERGING_EVIDENCE`: kết quả khi chỉ một nhánh có tín hiệu hoặc không có tín hiệu.

Các mức `STRONG/MODERATE/WEAK/NONE` mô tả cấu trúc DOM, không phải confidence, xác suất hay xác minh rằng ảnh chứng thực cho nội dung trang. UI chỉ cảnh báo trên trang với bằng chứng cấu trúc mạnh; hai nhánh cùng cảnh báo nhưng không có liên kết hoặc liên kết yếu chỉ được trình bày trong kết quả quét để người dùng xem xét.

## Phân biệt với điểm xác suất chung

Plugin late-fusion logistic trong thiết kế trước đã được gỡ khỏi source vì chưa có tập trang–media ghép cặp để huấn luyện và hiệu chuẩn. Runtime hiện dùng DOM_RELATION_EVIDENCE_GRAPH_RULES_V1; hai điểm model không được gộp thành xác suất.

## Vì sao không đưa SigLIP2 vào luồng chính

SigLIP2/CLIP không thuộc phương pháp runtime; các script thăm dò encoder đã được gỡ khỏi source.

## Đánh giá đã chuẩn bị

Notebook `backend/notebooks/paired_deepfake_phishing_fusion_evaluation.ipynb` có EDA, kiểm tra hash/provenance và tách nhóm, so sánh Deepfake-only, Phishing-only, OR/AND, ON-4C cũ, các mức đồ thị cùng ablation, bootstrap theo group và phân tích lỗi. Notebook chỉ tính metric khi có `fusion_relation_annotations.csv` đã adjudicate cho cả selection và test; khi chưa có file, nó ghi trạng thái chưa đánh giá và không tạo số liệu giả.

## Phạm vi đóng góp

Đóng góp hiện có là một lớp hợp nhất bằng chứng có cấu trúc, nối dự đoán Deepfake cấp ảnh với tín hiệu Phishing và CTA cấp trang, đồng thời giữ vết giải thích theo từng ảnh. Đây là cải tiến pipeline và cách tổ chức bằng chứng trong ứng dụng, không phải kiến trúc học sâu fusion mới. Tác dụng giảm false alert hoặc cải thiện recall chỉ được kết luận sau khi chạy notebook trên tập trang–media độc lập có nhãn.
