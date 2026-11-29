# DeepGuard Backend

FastAPI backend for the DeepGuard browser extension. The data pipelines and API contracts are independent of model architecture, framework and weight format. No best model is bundled or selected for the Phishing module.

## Run

```powershell
cd D:\DATN\backend
.\venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
```

API documentation is at `http://localhost:8000/docs`; adapter readiness is at `http://localhost:8000/health`.

## Model status

Without supplied model assets, Deepfake and Phishing endpoints still validate and preprocess inputs, then return `MODEL_NOT_CONFIGURED` with null model scores. Phishing also returns separate provisional `HEURISTIC_ONLY` rule indicators and a points score; this is not an AI prediction or calibrated probability, and Low does not mean Safe. Heuristic points are excluded from Full Fusion. The old `DEMO_MODE` flag is ignored. Only `MOCK_ADAPTERS=true` enables explicitly labeled integration mocks; mock outputs are not fused into a Full Fusion risk score.

Full Fusion defaults to `FUSION_STRATEGY=disabled`. It reports branch results and evidence without an overall score until both model branches are available and a configured strategy returns a calibrated score plus validation dataset and calibration metadata. Model XAI is shown only when an adapter supplies evidence; rule explanations remain explicitly heuristic.

Phishing rule thresholds are provisional and configurable with `PHISHING_RISK_MEDIUM`, `PHISHING_RISK_HIGH`, `PHISHING_RISK_CRITICAL`; point weights can be overridden with the `PHISHING_RULE_POINTS` JSON environment setting. The pipeline never fetches page URLs, reads form values or saves the collected page text.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the input pipelines, adapter contracts, model paths/version configuration, API response statuses, scan modes and integration steps. Keep the existing model folders `../moduleDeepfake` and `../modulePhishing`.
