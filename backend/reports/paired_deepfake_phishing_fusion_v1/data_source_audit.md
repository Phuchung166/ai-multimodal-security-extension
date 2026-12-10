# Rà soát nguồn dữ liệu cho fusion Deepfake–Phishing

**Ngày rà soát:** 08/12/2026  
**Mục tiêu:** tìm dữ liệu công khai có snapshot trang, media khuôn mặt, nhãn phishing/fraud, nhãn thao tác media và bằng chứng liên hệ media–claim–CTA.

## Kết luận

Chưa tìm thấy benchmark công khai đã có đầy đủ nhãn trang–media và quan hệ claim–CTA để tính metric joint. Dữ liệu ảnh phishing và dữ liệu Deepfake độc lập không thể ghép ngẫu nhiên thành cặp. Notebook đã có phương pháp và các bước đánh giá, nhưng chưa có cơ sở dữ liệu để tính kết quả strict.

## ScamWeb

- Dataset card ghi benchmark frozen gồm 5.658 trang, 3.416 trang scam được chuyên gia gán nhãn, 2.242 trang benign, 25 subtype và screenshot/annotation; public release không gồm MHTML gốc, muốn lấy MHTML cần liên hệ tác giả. [Dataset card](https://huggingface.co/datasets/kirco567/ScamWeb-Dataset)
- Bài báo mô tả collection rộng hơn 10.000 trang, có screenshot và MHTML đã kiểm toán; đó không đồng nghĩa mọi artifact đều có trong public release. [Bài báo ScamWeb](https://arxiv.org/abs/2612.01254)
- Bộ lọc local theo subtype `Phishing` có 111 candidate screenshot trong revision `b01777014803593e6ff32fa6f1182fed2d546d77`. Đã tải được 49/111 ảnh trước khi Dataset Viewer/CDN trả HTTP 429. Các contact sheet được rà sơ bộ: một số screenshot có ảnh người, nhưng screenshot không chứng minh ảnh là Deepfake/AI-generated và không cung cấp DOM để xác định cùng khối ảnh–CTA. Không gán nhãn media hoặc đưa các ảnh này vào metric.
- 49 ảnh được giữ local trong `backend/data/scamweb_local_review/` để kiểm tra thủ công; thư mục bị ignore, không phát tán lại. 62 candidate chưa tải do rate limit. Phần đã tải chỉ phục vụ sàng lọc, không phải tập paired.

## Các nguồn bổ trợ

| Nguồn | Có thể dùng | Không thể thay thế |
|---|---|---|
| [Unit 42 deepfake-scam report](https://unit42.paloaltonetworks.com/dynamics-of-deepfake-scams/) | Báo cáo 12 lead trong casebook local, có URL trang/video và mô tả chiến dịch thật. Báo cáo ghi nhiều ca là investment scam hoặc giveaway/payment fraud. | Casebook chưa có raw asset, snapshot đã kiểm chứng, nhãn hai annotator hay DOM. Các ca hiện `eligible_for_model_metrics=no`; không đưa vào test strict. |
| [PhreshPhish](https://huggingface.co/datasets/phreshphish/phreshphish) | Có HTML/URL phishing và benign; bản v1.0.1 bổ sung khoảng 200k mẫu thu từ tháng 3–12/2025. Có thể đánh giá riêng nhánh Phishing. | Không có nhãn Deepfake theo media hoặc quan hệ ảnh–claim–CTA; quy mô lưu trữ lớn và không phải paired benchmark. |
| [Microsoft-Northwestern WITNESS](https://www.microsoft.com/en-us/research/publication/the-microsoft-northwestern-witness-benchmark-for-deepfake-detection/) | Benchmark hơn 50.000 artifact để đánh giá detector media trong bối cảnh thực tế. | Được mô tả là evaluation-only; không có nhãn trang phishing/CTA ghép cùng media. Không dùng làm dữ liệu train hoặc joint test. |
| Phish360 + HiDF | Kiểm tra từng nhánh hoặc risk-any riêng. | Hai nguồn độc lập, không có quan hệ trang–media; không ghép ngẫu nhiên để tính fusion. |
| ScamWorld local pilot | Nguồn kiểm tra exact image-to-endorsement mapping trên trang tái dựng. | Pilot nhỏ, trang tái dựng, chưa có nhãn phishing/Deepfake độc lập; chỉ là controlled case study, không phải metric thực tế. |

## Điều kiện mở đánh giá strict

Mỗi hàng trong `fusion_relation_annotations.csv` phải gắn đúng một media với một snapshot trang; ghi hash, nguồn, quyền sử dụng, điểm/phiên bản detector và tín hiệu runtime. Hai người gán độc lập `page_label`, `media_label`, `claim_link_label`, `action_link_label`, `sensitive_action_label`; adjudicator chốt `relation_label`. Chỉ chấm khi `selection` và `test` đều có hai lớp, tách theo domain/campaign/source/hash.

Tới thời điểm rà soát, `backend/data/fusion_relation_annotations.csv` chưa tồn tại. Vì vậy chưa có metric trên nhãn quan hệ trang–media cho đồ thị DOM. SigLIP2/CLIP không thuộc phương pháp runtime; notebook không dùng bộ ghép risk-any để thay cho nhãn quan hệ.
