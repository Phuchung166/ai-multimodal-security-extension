# DeepGuard pipeline and model integration

## Current boundaries

- `extension/content/content_script.js` is the browser input collector. It reads page title and visible text, plus bounded link/form metadata. It never reads form values, passwords, OTPs or input values. Before Phishing/Fusion requests, the popup sends only the URL origin plus numeric URL-shape metadata; it strips path, query values, fragment and user-info.
- The popup’s cached Full Security result stores the URL origin plus non-reversible shape counts for path/query matching, and omits the page title. It does not cache page text or URL query/path values.
- The popup owns the three user flows: **Deepfake Scan** opens the media selector; **Phishing Scan** submits page inputs; **Full Security Scan** submits images and page inputs to the fusion orchestrator. Image selections remain limited to 10. Video capture remains in the Deepfake Scan flow and is limited to 120 seconds.
- `backend/services/pipelines/` validates and normalizes inputs. Phishing feature extraction is model-independent and separated into URL, content and behavior groups. URL paths and query values are reduced to numeric metadata; form/link destinations are reduced to host metadata. The Phishing backend never fetches submitted URLs, follows redirects, executes page JavaScript or performs WHOIS. The popup samples frames from the visible native video because cross-origin and DRM rules can prevent backend downloads; the backend validates and decodes submitted frames. Neither layer performs inference outside the model adapter.
- `backend/services/model_adapters/` owns model loading, model-specific preprocessing, inference, postprocessing and metadata. Pipelines call adapters through `interfaces.py` and `registry.py`.
- `backend/services/fusion_engine.py` aggregates branch evidence but never applies an implicit weighted average. A combined score is available only when both branches have valid model scores and an opt-in fusion strategy returns a calibrated score with validation status, dataset and calibration method.
- Schemas in `backend/schemas/` are the model-independent API contracts. Model names and weight formats are not used by the extension.

## API

- `GET /health` reports each adapter’s `configured`, `loaded`, `version` and `error` state.
- `POST /api/v1/deepfake/analyze` validates and analyzes selected images.
- `POST /api/v1/deepfake/video/analyze` analyzes browser-captured frames within one selected segment. It requires a video scan session.
- `POST /api/v1/phishing/analyze` validates and normalizes page inputs before invoking the Phishing adapter.
- `POST /api/v1/fusion/analyze` runs both branches concurrently, preserves their statuses and evidence, and calls only an explicitly configured strategy. `FUSION_STRATEGY=disabled` is the default.
- Responses include pipeline states `COMPLETED`, `PARTIAL`, `NO_DATA`, `MODEL_NOT_CONFIGURED`, `MODEL_ERROR`, `PROCESSING`, `MOCK` or `CANCELLED`, plus separate `assessment_status`, `fusion_score_available`, `fusion_validation_status`, `missing_branches`, branch summaries and evidence indicators. A completed orchestration does not imply a completed risk assessment. Missing, failed and mock scores are never treated as zero.

## Phishing analysis semantics

- `backend/services/pipelines/phishing.py` validates URL and DOM payload bounds and creates a credential-free origin. `phishing_features.py` emits `phishing_features_v1`: `url_features`, `content_features` and `behavior_features`. It uses the locally bundled Public Suffix List via `tldextract` with suffix-list updates disabled, and the small offline brand reference at `../modulePhishing/brand_domains.json`.
- URL features include URL/domain/path lengths, path depth, query count, dots/hyphens/special-character count, digit ratio, IP host, HTTP/S, subdomain count, shortener, Unicode/punycode and close brand-domain matches. URL query names and values are not sent by the extension; direct API callers also have their query values discarded before adapter input and response generation.
- Content features include bounded title/text length, keyword categories for login, account verification, OTP, banking/payment, urgency and prizes, plus link/form metadata. The raw visible text is transient adapter input, is not included in the API response, and is not saved by this pipeline. Website text is data, never an instruction to the pipeline.
- Behavior features use metadata only: password/email/payment input *types*, form destination hosts, external link domains, new-window links and meta-refresh declarations. Values are never read. Actual browser redirects and popups are currently `null`/not observed; meta-refresh destinations are recorded as hostnames only and are never followed.
- Rule indicators are grouped by URL structure, brand impersonation, content lure, credential collection and redirect behavior. Points are explicit configurable weights; the total is `min(100, sum of distinct indicator-group points)`, URL-structure and content groups are capped, and thresholds default to 20/40/70 points for Medium/High/Critical. These are provisional rules, not probabilities. The score and `risk_level` live only inside `heuristic_analysis`, with `status: HEURISTIC_ONLY`, `is_probability: false` and a visible disclaimer. Low heuristic points do not mean safe.
- `overall_score` is retained for API compatibility and represents the model adapter score only. `model_prediction_score` makes that meaning explicit. `calibrated_risk_score` and `final_risk_assessment` remain `null` until validation data and a calibration/final-assessment policy exist. In the no-model state, `classification`, model scores and confidence stay `null`; the pipeline returns `MODEL_NOT_CONFIGURED` while still returning features and rule explanations.
- Model explanations come only from adapter-supplied evidence and contributions. Empty explanations remain `NOT_AVAILABLE`; missing models and inference errors are surfaced explicitly. Phishing rule explanations remain separate from model XAI, and heuristic points are not model scores.
- Deepfake video responses preserve per-frame timestamps, statuses and model explanations when supplied. No heatmap or feature attribution is generated unless the model adapter returns a real artifact.
- Configure a fusion plugin with `FUSION_STRATEGY=package.module:StrategyClass`. It implements `combine(deepfake, phishing)` and returns `FusionStrategyResult`. The engine accepts its score only when it declares `VALIDATED`, a named validation dataset, an explicit calibration method, the configured strategy name, and `CALIBRATED_RISK_SCORE` or `CALIBRATED_PROBABILITY`.

Phishing request example (the extension applies this privacy reduction before sending):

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

`page_url_metrics` are shape counts computed in the extension before its URL path/query are reduced to the origin; query names and values are never included.

Representative response fields for that request (rule points are provisional and the model remains absent):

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

The response retains the existing status and score fields and adds `model_prediction_score`, `calibrated_risk_score`, `final_risk_assessment`, expanded `url_analysis`, `content_analysis.keyword_categories`, `behavior_analysis`, `rule_indicators` and `heuristic_analysis`. With the model absent, expect `status: MODEL_NOT_CONFIGURED`, `classification: null`, `overall_score: null`, and a separate `HEURISTIC_ONLY` assessment.

## Add or replace a model

1. Put the supplied model files in the existing module folder. The repository folder is named `modulePhishing` (not `moduleFhishing`), so that existing name is preserved.
2. Implement the adapter methods in the relevant adapter, or create a new class with `load_model()`, `validate_model()`, `preprocess()`, `predict()`, `postprocess()` and `get_model_info()`.
3. For a new adapter module, set `DEEPFAKE_ADAPTER=python.module:ClassName` or `PHISHING_ADAPTER=python.module:ClassName` in `backend/.env`.
4. Keep model-specific tokenization, face crop, resize, tensor conversion and output thresholds inside that adapter. Return a `NormalizedPrediction` with a stable classification, score from 0 to 100, optional calibrated confidence, processing time, model metadata and explanations.
5. Configure `DEEPFAKE_MODEL_VERSION` or `PHISHING_MODEL_VERSION`; restart the backend to load the adapter and verify `/health` reports `loaded: true`.

The default Deepfake adapter wraps the existing Keras loader and looks for weights under `moduleDeepfake/weights/` before the legacy `backend/models/weights/` path. It accepts the existing `<ACTIVE_MODEL>_selected.weights.h5` or `<ACTIVE_MODEL>.weights.h5` names. If the supplied model has a different architecture or format, replace/configure the adapter; changing model files never requires changing the extension/API. The default Phishing adapter deliberately remains unconfigured until its model adapter is supplied.

## No-model and mock modes

With no configured model, the pipelines still validate/decode inputs, extract common features and track branch state. Phishing additionally returns clearly labeled provisional rule indicators; it does not infer a Safe/Phishing classification. Deepfake does not infer Authentic/Deepfake from heuristics. `DEMO_MODE` is legacy and ignored for inference.

For integration-only simulation, set `MOCK_ADAPTERS=true` in `backend/.env` and restart. Responses are marked `MOCK`; Full Fusion will not combine mock scores into a risk verdict. Turn it off for real use. Do not use mock output in benchmarks.

## Run and verify

From `D:\DATN\backend`:

```powershell
.\venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
```

Open `http://localhost:8000/health` to check each adapter. Load `D:\DATN\extension` as an unpacked Chrome extension. Use **Phishing Scan** to verify page-input collection; use **Deepfake Scan** to select images/video; use **Full Security Scan** to verify parallel branches and fusion status. Without supplied weights, `MODEL_NOT_CONFIGURED` is the expected result. For integration smoke checks, enable the explicit mock adapter and verify the response says `MOCK`, then disable it.

Run the backend unit/integration checks from `D:\DATN\backend` with `.\venv\Scripts\python.exe -m unittest discover -s tests -v`. They cover URL and phishing feature handling, privacy, model XAI normalization and redaction, rule/model explanation separation, Fusion API contracts, branch failure states, and the validated-strategy score gate.
