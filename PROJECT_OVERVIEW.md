# DeepGuard AI — Tổng quan dự án

> Tài liệu bàn giao nhanh cho các thành viên phát triển. Nội dung phản ánh code và cấu hình hiện có trong repository; **không đồng nghĩa các model AI đã được tích hợp hoặc chạy thành công**.

## 1. Mục tiêu

DeepGuard là extension Chromium hỗ trợ phân tích an ninh website theo ba luồng:

- **Deepfake Scan:** chọn ảnh hoặc video trên trang để phân tích media.
- **Phishing Scan:** phân tích URL, nội dung hiển thị và metadata DOM.
- **Full Security Scan:** chạy hai nhánh Deepfake và Phishing, sau đó yêu cầu Fusion tổng hợp nếu có đủ kết quả và chiến lược Fusion đã được kiểm định.

## 2. Trạng thái hiện tại

| Phần | Đã có | Còn thiếu / trạng thái thực tế |
|---|---|---|
| Extension | Chrome Manifest V3, popup, ba chế độ quét, trang chi tiết, Media Scanner, settings và gọi API | Cần kiểm thử trực tiếp trên Chrome sau mỗi thay đổi giao diện/luồng |
| Phishing pipeline | Chuẩn hóa URL, trích xuất feature URL/nội dung/hành vi, luật heuristic, evidence và khuyến nghị | **Chưa có model Phishing thật.** Adapter mặc định là placeholder |
| Deepfake pipeline | Kiểm tra/giải mã ảnh, adapter Keras baseline, tiền xử lý khuôn mặt, inference API và video qua các frame trình duyệt chụp | **Chưa có file weights trong repository.** Adapter chỉ chạy nếu weights tương thích kiến trúc hiện có |
| XAI | Trả và hiển thị evidence do model/luật cung cấp; tách XAI model khỏi giải thích heuristic | Không tự sinh heatmap hoặc giải thích khi backend/model không cung cấp |
| Fusion | Orchestrator chạy hai nhánh, giữ trạng thái nhánh thiếu/lỗi và chặn điểm mock | Mặc định `FUSION_STRATEGY=disabled`; chưa có điểm rủi ro tổng hợp |
| Kiểm thử | Có unit/integration tests cho Phishing, XAI và Fusion contracts | Chưa xác nhận bằng kiểm thử trên extension Chrome hoặc với weights thật |

**Kỳ vọng khi chạy với repository hiện tại:** `/health` có thể trả `MODEL_NOT_CONFIGURED`; Phishing có thể trả thêm heuristic points tạm thời. Điểm heuristic không phải dự đoán AI, không phải xác suất và điểm thấp không chứng minh website an toàn. Mock chỉ dùng kiểm tra tích hợp, không phải inference thật và không được dùng làm benchmark.

## 3. Cấu trúc liên quan

```text
extension/                         Chrome extension (HTML/CSS/JavaScript thuần)
  popup/                           Dashboard, Media Scanner, kết quả và settings
  content/content_script.js        Thu thập nội dung/metadata khi được popup yêu cầu
backend/                           FastAPI, schemas, pipeline và adapter model
  routers/                         API endpoints
  services/pipelines/              Chuẩn hóa input và trích xuất feature
  services/model_adapters/         Nạp model, inference và chuẩn hóa kết quả
  services/fusion_engine.py        Tổng hợp kết quả có điều kiện kiểm định
  tests/                            Backend tests
moduleDeepfake/                    Notebook và vị trí tích hợp model Deepfake
modulePhishing/                    Notebook, brand_domains.json và vị trí model Phishing
```

Extension dùng JavaScript thuần, không có bước build frontend. Backend dùng FastAPI/Pydantic; Deepfake mặc định dùng TensorFlow/Keras cùng OpenCV/Pillow.

## 4. Model thật đặt ở đâu?

### Deepfake

Adapter mặc định tìm weights tại:

```text
moduleDeepfake/weights/<ACTIVE_MODEL>_selected.weights.h5
moduleDeepfake/weights/<ACTIVE_MODEL>.weights.h5
```

Thư mục legacy `backend/models/weights/` cũng được kiểm tra. Tên model mặc định là `xception`; các tên baseline cấu hình sẵn gồm `xception`, `resnet50`, `efficientnet_b4` và `mobilenetv3_large`.

Ví dụ với cấu hình mặc định:

```text
moduleDeepfake/weights/xception_selected.weights.h5
```

Các weights phải khớp với kiến trúc được dựng trong `backend/services/model_loader.py`, bao gồm input size, preprocessing và classifier head. Adapter mặc định kỳ vọng output sigmoid một giá trị; ngưỡng phân loại mặc định là `DEEPFAKE_THRESHOLD=0.5`. Điểm trả về được đánh dấu `MODEL_SCORE_UNCALIBRATED`.

**Lưu ý:** model có kiến trúc khác, output khác, hoặc model frequency-fusion trong `deepfake-with-frq.ipynb` không thể chỉ đổi tên file rồi nạp bằng adapter baseline. Khi đó cần viết adapter riêng, đặt kiến trúc/preprocess/postprocess trong adapter và cấu hình `DEEPFAKE_ADAPTER=module.path:ClassName`.

Cấu hình liên quan trong `backend/.env`:

```dotenv
ACTIVE_MODEL=xception
DEEPFAKE_MODEL_VERSION=<tên phiên bản model>
DEEPFAKE_THRESHOLD=0.5
```

### Phishing

Đặt tokenizer, vectorizer, model và metadata trong thư mục hiện có:

```text
modulePhishing/
```

Hiện **không có đường dẫn/tên file weights Phishing được adapter tự nhận**. Cần hoàn thiện một adapter để đọc asset, chuyển feature sang input model, chạy inference và trả kết quả theo contract chung. Adapter nhận feature groups `url_features`, `content_features`, `behavior_features` từ pipeline. Có thể đặt code trong `backend/services/model_adapters/` hoặc module phù hợp, sau đó cấu hình:

```dotenv
PHISHING_ADAPTER=services.model_adapters.<module>:<ClassName>
PHISHING_MODEL_VERSION=<tên phiên bản model>
```

Adapter cần trả `NormalizedPrediction`: status, classification, score 0–100, `score_type`, metadata phiên bản và explanation/evidence nếu model thật sự cung cấp. Chỉ đặt file model vào `modulePhishing/` **chưa đủ** để inference hoạt động.

### Quản lý file model

Weights thường lớn. Trước khi đưa lên Git, nhóm nên thống nhất Git LFS hoặc kho lưu model dùng chung; không commit virtualenv, dataset, cache hay checkpoint thừa. Ghi lại phiên bản, nguồn dữ liệu, checksum và cấu hình tiền xử lý của weights để thành viên khác tái lập được môi trường.

## 5. Fusion: điều kiện để có kết quả tổng hợp

`FUSION_STRATEGY` mặc định là `disabled`. Không được bật bằng cách lấy trung bình hoặc cộng điểm hai model tùy ý. Engine chỉ chấp nhận chiến lược trả về điểm đã hiệu chuẩn cùng:

- `VALIDATED` status;
- tên tập validation/held-out dataset;
- phương pháp calibration;
- loại điểm `CALIBRATED_RISK_SCORE` hoặc `CALIBRATED_PROBABILITY`.

Chỉ cấu hình `FUSION_STRATEGY=package.module:StrategyClass` sau khi chiến lược và dữ liệu kiểm định đã sẵn sàng. Nếu thiếu một nhánh, API giữ kết quả nhánh còn lại nhưng không coi nhánh thiếu là an toàn và không tạo Fusion score.

## 6. API và cách chạy

| Method | Endpoint | Chức năng |
|---|---|---|
| `GET` | `/health` | Trạng thái backend và model adapters |
| `POST` | `/api/v1/deepfake/analyze` | Phân tích tối đa 10 ảnh |
| `POST` | `/api/v1/deepfake/session` | Tạo phiên Media Scanner |
| `POST` | `/api/v1/deepfake/video/analyze` | Phân tích frame của một đoạn video tối đa 120 giây |
| `POST` | `/api/v1/phishing/analyze` | Phân tích Phishing và heuristic |
| `POST` | `/api/v1/fusion/analyze` | Chạy hai nhánh và Fusion nếu đủ điều kiện |

Chạy backend từ PowerShell:

```powershell
cd D:\DATN\backend
.\venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
```

Kiểm tra `http://localhost:8000/health` và tài liệu API tại `http://localhost:8000/docs`. Nạp extension bằng **Load unpacked** trong `chrome://extensions`, chọn thư mục `D:\DATN\extension`.

Chạy backend tests:

```powershell
cd D:\DATN\backend
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

Để thử contract tích hợp, có thể bật `MOCK_ADAPTERS=true` trong `backend/.env`, khởi động lại backend rồi xác nhận kết quả hiện rõ `MOCK`. Tắt mock trước khi thử model thật hoặc đo chất lượng.

## 7. Quyền riêng tư và giới hạn dữ liệu

- Content script được khai báo trên `<all_urls>` nhưng thu thập dữ liệu khi popup gửi yêu cầu scan.
- Collector lấy tối đa khoảng 20.000 ký tự văn bản hiển thị cùng metadata DOM; không đọc giá trị người dùng nhập trong form.
- Trước request Phishing/Fusion, extension bỏ path, query, fragment và thông tin đăng nhập khỏi URL; chỉ gửi origin cùng các số đo cấu trúc URL. Văn bản trang vẫn được gửi tới API endpoint đang cấu hình khi người dùng chủ động quét.
- Pipeline Phishing không truy cập/fetch website hay theo redirect; dữ liệu văn bản không được pipeline lưu vào kết quả.
- Media Scanner cho phép tối đa 10 ảnh hoặc một video, giới hạn đoạn video 120 giây; Full Scan dùng tối đa 10 ảnh tìm thấy trên trang.

## 8. Việc nhóm cần làm tiếp

1. Chốt phiên bản model Deepfake và Phishing, label mapping, preprocessing và output schema.
2. Đặt weights Deepfake đúng tên/kiến trúc hoặc viết adapter nếu model không tương thích baseline.
3. Viết adapter Phishing thật; model hiện tại chưa được nạp/inference.
4. Chạy `/health`, backend tests, rồi thử extension end-to-end với model thật.
5. Đánh giá model trên tập hold-out; ghi rõ metric, ngưỡng và giới hạn trước khi hiển thị kết luận.
6. Chỉ xây/bật Fusion sau khi có calibration và validation dataset.
7. Trước khi expose backend ra mạng, rà soát bảo mật cấu hình server và luồng backend tải ảnh từ URL.

## 9. Tài liệu tham khảo trong repo

- [Backend README](backend/README.md)
- [Backend architecture và API contracts](backend/ARCHITECTURE.md)
- [Deepfake adapter guide](moduleDeepfake/MODEL_ADAPTER_GUIDE.md)
- [Phishing adapter guide](modulePhishing/MODEL_ADAPTER_GUIDE.md)
