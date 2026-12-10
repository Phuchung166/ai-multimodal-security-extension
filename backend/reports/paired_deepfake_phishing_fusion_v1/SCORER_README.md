# Đánh giá đồ thị bằng chứng DOM

Notebook: `backend/notebooks/paired_deepfake_phishing_fusion_evaluation.ipynb`.

## Input

1. Sao chép `backend/data/fusion_relation_annotation_template.csv` thành `backend/data/fusion_relation_annotations.csv`.
2. Mỗi hàng là một media trong snapshot trang. Liệt kê đầy đủ media trong phạm vi quét.
3. Hai người gán nhãn độc lập; adjudicate trước khi tính metric. Quy tắc gán nhãn nằm ở `backend/data/FUSION_RELATION_ANNOTATION_GUIDE.md`.
4. Dùng `selection` làm development và `test` làm kiểm định cuối. Tách theo domain/campaign/source/hash.
5. Ghi score, score type, phiên bản detector, cờ runtime, quan hệ DOM, đường dẫn snapshot/ảnh, hash, nguồn và quyền sử dụng.

## Phương pháp và phép đo

Runtime dựng đồ thị nhỏ từ trang, ảnh, caption/alt hoặc văn bản gần ảnh, CTA và hai cờ detector. Quan hệ được chia STRONG/MODERATE/WEAK/NONE. STRONG + Deepfake + Phishing + CTA nhạy cảm tạo `STRUCTURAL_CONVERGENCE`; mức vừa/yếu trả `REVIEW_RELATIONAL_SUPPORT`. Không huấn luyện fusion, không dùng SigLIP2, không gộp hai điểm detector thành xác suất.

Notebook so sánh từng nhánh, OR/AND hai nhánh, ON-4C cũ và phương pháp đồ thị mới; ablation lần lượt bỏ ngữ cảnh gắn ảnh, semantic-container và CTA. Metric chính là precision, recall, F1, specificity, FPR, balanced accuracy, MCC, confusion matrix và bootstrap paired theo group. AUC/AP chỉ báo riêng cho hai điểm detector.

## Trạng thái

Notebook chỉ tính kết quả khi có annotation paired đã adjudicate và snapshot/ảnh xác minh được hash. Hiện chưa có `fusion_relation_annotations.csv`, nên chưa có metric thực nghiệm cho phương pháp đồ thị. Phish360 + HiDF ghép ngẫu nhiên không được dùng làm tập test quan hệ.
