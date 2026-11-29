# Pipeline DeepGuard và tích hợp mô hình

## Phạm vi và trách nhiệm hiện tại

- `extension/content/content_script.js` thu thập đầu vào trên trình duyệt. Script đọc tiêu đề, phần văn bản hiển thị và một lượng giới hạn metadata của liên kết/biểu mẫu. Script không đọc giá trị biểu mẫu, mật khẩu, OTP hay nội dung người dùng nhập. Trước khi gửi yêu cầu Phishing/Fusion, popup chỉ gửi origin của URL cùng metadata dạng số mô tả cấu trúc URL; đường dẫn, giá trị query, fragment và thông tin đăng nhập trong URL được loại bỏ.
- Kết quả Full Security được lưu tạm trong popup chỉ giữ origin URL và số liệu cấu trúc không thể đảo ngược để đối chiếu đường dẫn/query, đồng thời bỏ tiêu đề trang. Popup không lưu văn bản trang hay giá trị đường dẫn/query URL.
- Popup điều phối ba luồng: **Deepfake Scan** mở bộ chọn nội dung đa phương tiện; **Phishing Scan** gửi dữ liệu trang; **Full Security Scan** gửi ảnh và dữ liệu trang tới bộ điều phối Fusion. Mỗi lượt chọn tối đa 10 ảnh. Việc lấy video vẫn nằm trong luồng Deepfake Scan và giới hạn tối đa 120 giây.
- `backend/services/pipelines/` kiểm tra và chuẩn hóa đầu vào. Việc trích xuất đặc trưng Phishing không phụ thuộc mô hình, chia thành các nhóm URL, nội dung và hành vi. Đường dẫn cùng giá trị query được rút gọn thành metadata dạng số; đích của biểu mẫu/liên kết được rút gọn thành metadata tên máy chủ. Backend Phishing không truy cập URL được gửi lên, không theo redirect, không chạy JavaScript của trang và không tra cứu WHOIS. Popup lấy mẫu frame từ video đang hiển thị vì quy tắc cross-origin và DRM có thể chặn việc backend tải video. Backend kiểm tra và giải mã các frame nhận được. Việc suy luận chỉ do adapter mô hình thực hiện.
- `backend/services/model_adapters/` chịu trách nhiệm nạp mô hình, tiền xử lý riêng cho mô hình, suy luận, hậu xử lý và metadata. Pipeline gọi adapter thông qua `interfaces.py` và `registry.py`.
- `backend/services/fusion_engine.py` tổng hợp bằng chứng từ các nhánh nhưng không tự ý tính trung bình có trọng số. Chỉ có điểm tổng hợp khi cả hai nhánh có điểm mô hình hợp lệ và chiến lược Fusion được bật rõ ràng trả về điểm đã hiệu chuẩn, trạng thái kiểm định, tập dữ liệu và phương pháp hiệu chuẩn.
- Các schema trong `backend/schemas/` là hợp đồng API độc lập với mô hình. Extension không phụ thuộc vào tên mô hình hay định dạng weights.

## Các API

- `GET /health` trả trạng thái `configured`, `loaded`, `version` và `error` của từng adapter.
- `POST /api/v1/deepfake/analyze` kiểm tra và phân tích các ảnh được chọn.
- `POST /api/v1/deepfake/video/analyze` phân tích các frame trình duyệt đã lấy trong một đoạn video được chọn. API yêu cầu có phiên quét video.
- `POST /api/v1/phishing/analyze` kiểm tra, chuẩn hóa dữ liệu trang rồi gọi adapter Phishing.
- `POST /api/v1/fusion/analyze` chạy đồng thời hai nhánh, giữ lại trạng thái và bằng chứng của từng nhánh, sau đó chỉ gọi chiến lược được cấu hình rõ ràng. Mặc định là `FUSION_STRATEGY=disabled`.
- Phản hồi có trạng thái pipeline `COMPLETED`, `PARTIAL`, `NO_DATA`, `MODEL_NOT_CONFIGURED`, `MODEL_ERROR`, `PROCESSING`, `MOCK` hoặc `CANCELLED`, cùng các trường riêng `assessment_status`, `fusion_score_available`, `fusion_validation_status`, `missing_branches`, phần tóm tắt từng nhánh và chỉ báo bằng chứng. Điều phối hoàn tất không có nghĩa là đánh giá rủi ro đã hoàn tất. Điểm bị thiếu, lỗi hoặc giả lập không bao giờ được coi là 0.

## Quy tắc phân tích Phishing

- `backend/services/pipelines/phishing.py` kiểm tra giới hạn URL và dữ liệu DOM, đồng thời tạo origin đã loại thông tin đăng nhập. `phishing_features.py` tạo `phishing_features_v1` gồm `url_features`, `content_features` và `behavior_features`. Pipeline dùng Public Suffix List được đóng gói cục bộ qua `tldextract` và tắt cập nhật danh sách hậu tố; danh sách thương hiệu ngoại tuyến nằm tại `../modulePhishing/brand_domains.json`.
- Đặc trưng URL gồm độ dài URL/tên miền/đường dẫn, độ sâu đường dẫn, số query, số dấu chấm/gạch nối/ký tự đặc biệt, tỷ lệ chữ số, máy chủ dạng IP, HTTP/S, số subdomain, dịch vụ rút gọn URL, Unicode/punycode và mức độ gần với tên miền thương hiệu. Extension không gửi tên hay giá trị query. Với bên gọi API trực tiếp, giá trị query cũng bị loại bỏ trước khi chuyển đầu vào cho adapter và tạo phản hồi.
- Đặc trưng nội dung gồm độ dài tiêu đề/văn bản có giới hạn, nhóm từ khóa về đăng nhập, xác minh tài khoản, OTP, ngân hàng/thanh toán, tính khẩn cấp và giải thưởng, cùng metadata liên kết/biểu mẫu. Văn bản hiển thị thô chỉ được chuyển tạm thời cho adapter, không đưa vào phản hồi API và không được pipeline lưu lại. Văn bản website được xem là dữ liệu, không phải chỉ thị cho pipeline.
- Đặc trưng hành vi chỉ dùng metadata: *loại* trường nhập mật khẩu/email/thanh toán, tên máy chủ nhận dữ liệu của biểu mẫu, tên miền liên kết ngoài, liên kết mở cửa sổ mới và khai báo meta-refresh. Pipeline không đọc giá trị nhập. Redirect và popup thực tế của trình duyệt hiện là `null`/chưa được quan sát; đích meta-refresh chỉ được ghi lại dưới dạng tên máy chủ và không bao giờ được truy cập.
- Các chỉ báo luật được chia theo cấu trúc URL, giả mạo thương hiệu, nội dung dụ dỗ, thu thập thông tin đăng nhập và hành vi chuyển hướng. Điểm dùng trọng số tường minh, có thể cấu hình; tổng điểm là `min(100, tổng điểm của các nhóm chỉ báo riêng biệt)`. Điểm của nhóm cấu trúc URL và nội dung có giới hạn; ngưỡng mặc định cho Medium/High/Critical lần lượt là 20/40/70. Đây là luật tạm thời, không phải xác suất. Điểm và `risk_level` chỉ nằm trong `heuristic_analysis`, có `status: HEURISTIC_ONLY`, `is_probability: false` và thông báo giới hạn rõ ràng. Điểm heuristic thấp không có nghĩa là an toàn.
- `overall_score` được giữ lại để tương thích API và chỉ đại diện cho điểm từ adapter mô hình. `model_prediction_score` nêu rõ ý nghĩa đó. `calibrated_risk_score` và `final_risk_assessment` vẫn là `null` cho đến khi có dữ liệu kiểm định cùng chính sách hiệu chuẩn/đánh giá cuối. Khi chưa có mô hình, `classification`, điểm mô hình và confidence đều là `null`; pipeline trả `MODEL_NOT_CONFIGURED` nhưng vẫn trả đặc trưng và giải thích từ luật.
- Giải thích của mô hình chỉ lấy từ bằng chứng và mức đóng góp do adapter cung cấp. Nếu không có giải thích, trạng thái vẫn là `NOT_AVAILABLE`; trường hợp thiếu mô hình hoặc lỗi suy luận được nêu rõ. Giải thích luật Phishing được tách khỏi XAI của mô hình; điểm heuristic không phải điểm mô hình.
- Phản hồi phân tích video Deepfake giữ timestamp, trạng thái từng frame và giải thích của mô hình nếu có. Hệ thống không tự tạo heatmap hay attribution đặc trưng trừ khi adapter mô hình trả về artifact thực.
- Cấu hình plugin Fusion bằng `FUSION_STRATEGY=package.module:StrategyClass`. Plugin triển khai `combine(deepfake, phishing)` và trả về `FusionStrategyResult`. Engine chỉ nhận điểm nếu kết quả khai báo `VALIDATED`, có tên tập dữ liệu kiểm định, phương pháp hiệu chuẩn cụ thể, tên chiến lược đã cấu hình và loại điểm `CALIBRATED_RISK_SCORE` hoặc `CALIBRATED_PROBABILITY`.

Ví dụ yêu cầu Phishing (extension đã rút gọn dữ liệu để bảo vệ quyền riêng tư trước khi gửi):

```json
{
  "url": "https://accounts.example.com/",
  "content": "Please verify your account and enter the OTP.",
  "dom": {
    "title": "Account verification",
    "page_url_metrics": {"url_length": 55, "path_length": 12, "path_depth": 2, "query_parameter_count": 2},
    "forms": [{"action": "https://collect.example/", "has_password": true, "has_email": true, "inputs": 3}],
    "links": []
  }
}
```

`page_url_metrics` là các số liệu cấu trúc do extension tính trước khi rút URL về origin; tên và giá trị query không bao giờ được gửi kèm.

Một phần phản hồi minh họa cho yêu cầu trên (điểm luật chỉ là tạm thời và chưa có mô hình):

```json
{
  "success": false,
  "status": "MODEL_NOT_CONFIGURED",
  "classification": null,
  "overall_score": null,
  "model_prediction_score": null,
  "calibrated_risk_score": null,
  "final_risk_assessment": null,
  "url_analysis": {
    "domain": "accounts.example.com",
    "registered_domain": "example.com",
    "scanned_url": "https://accounts.example.com/",
    "query_parameter_count": 2,
    "redirect_count": null
  },
  "rule_indicators": [
    {"id": "CONTENT_LURE", "source": "CONTENT", "points": 19, "evidence": ["Account verification wording: verify your account.", "OTP or verification-code wording: otp."]},
    {"id": "FORM_COLLECTION", "source": "BEHAVIOR", "points": 25, "evidence": ["1 password form(s) have a cross-domain action."]}
  ],
  "heuristic_analysis": {
    "status": "HEURISTIC_ONLY",
    "score": 44,
    "risk_level": "HIGH",
    "is_probability": false,
    "provisional": true,
    "thresholds": {"medium": 20, "high": 40, "critical": 70}
  }
}
```

Phản hồi giữ lại các trường trạng thái và điểm hiện có, đồng thời bổ sung `model_prediction_score`, `calibrated_risk_score`, `final_risk_assessment`, `url_analysis` chi tiết hơn, `content_analysis.keyword_categories`, `behavior_analysis`, `rule_indicators` và `heuristic_analysis`. Khi chưa có mô hình, dự kiến nhận `status: MODEL_NOT_CONFIGURED`, `classification: null`, `overall_score: null` và phần đánh giá riêng `HEURISTIC_ONLY`.

## Thêm hoặc thay mô hình

1. Đặt file mô hình được cung cấp trong thư mục module hiện có. Tên thư mục trong repository là `modulePhishing` (không phải `moduleFhishing`); hãy giữ nguyên tên hiện tại.
2. Triển khai các phương thức adapter trong adapter tương ứng hoặc tạo lớp mới gồm `load_model()`, `validate_model()`, `preprocess()`, `predict()`, `postprocess()` và `get_model_info()`.
3. Nếu tạo module adapter mới, đặt `DEEPFAKE_ADAPTER=python.module:ClassName` hoặc `PHISHING_ADAPTER=python.module:ClassName` trong `backend/.env`.
4. Đặt các bước riêng cho mô hình như tokenization, cắt khuôn mặt, đổi kích thước, chuyển tensor và ngưỡng đầu ra bên trong adapter. Trả về `NormalizedPrediction` với nhãn ổn định, điểm từ 0 đến 100, confidence đã hiệu chuẩn nếu có, thời gian xử lý, metadata mô hình và giải thích.
5. Cấu hình `DEEPFAKE_MODEL_VERSION` hoặc `PHISHING_MODEL_VERSION`; khởi động lại backend để nạp adapter và xác nhận `/health` trả `loaded: true`.

Adapter Deepfake mặc định dùng bộ nạp Keras hiện có và tìm weights trong `moduleDeepfake/weights/` trước đường dẫn cũ `backend/models/weights/`. Tên file được hỗ trợ là `<ACTIVE_MODEL>_selected.weights.h5` hoặc `<ACTIVE_MODEL>.weights.h5`. Nếu mô hình được cung cấp có kiến trúc hoặc định dạng khác, hãy thay/cấu hình adapter; thay đổi file mô hình không yêu cầu sửa extension/API. Adapter Phishing mặc định vẫn chưa được cấu hình cho đến khi có adapter của mô hình.

## Chế độ chưa có mô hình và chế độ giả lập

Khi chưa cấu hình mô hình, pipeline vẫn kiểm tra/giải mã đầu vào, trích xuất đặc trưng chung và theo dõi trạng thái từng nhánh. Phishing trả thêm chỉ báo luật tạm thời có gắn nhãn rõ ràng nhưng không suy luận phân loại Safe/Phishing. Deepfake không suy luận Authentic/Deepfake từ heuristic. Cờ cũ `DEMO_MODE` bị bỏ qua khi suy luận.

Để mô phỏng riêng việc tích hợp, đặt `MOCK_ADAPTERS=true` trong `backend/.env` rồi khởi động lại. Phản hồi được đánh dấu `MOCK`; Fusion toàn diện sẽ không gộp điểm giả lập thành kết luận rủi ro. Tắt chế độ này khi chạy thật. Không dùng đầu ra giả lập để đánh giá benchmark.

## Khởi chạy và kiểm tra

Từ thư mục `D:/DATN/backend`:

```powershell
.\venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
```

Mở `http://localhost:8000/health` để kiểm tra từng adapter. Nạp `D:/DATN/extension` vào Chrome bằng **Load unpacked**. Dùng **Phishing Scan** để kiểm tra việc thu thập dữ liệu trang; dùng **Deepfake Scan** để chọn ảnh/video; dùng **Full Security Scan** để kiểm tra hai nhánh chạy song song và trạng thái Fusion. Khi chưa có weights, `MODEL_NOT_CONFIGURED` là kết quả dự kiến. Để kiểm tra nhanh tích hợp, bật mock adapter rõ ràng, xác nhận phản hồi có trạng thái `MOCK`, rồi tắt lại.

Chạy kiểm tra unit/integration của backend tại `D:/DATN/backend` bằng `.\venv\Scripts\python.exe -m unittest discover -s tests -v`. Các kiểm tra bao gồm xử lý URL và đặc trưng Phishing, quyền riêng tư, chuẩn hóa và ẩn dữ liệu XAI của mô hình, tách giải thích luật khỏi giải thích mô hình, hợp đồng API Fusion, trạng thái lỗi của nhánh và điều kiện chấp nhận điểm từ chiến lược đã kiểm định.
