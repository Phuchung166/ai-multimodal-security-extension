# DeepGuard AI

DeepGuard is a Chromium browser extension with a FastAPI backend for analyzing suspicious web pages and media. The repository contains separate Deepfake and Phishing pipelines, plus a Full Scan flow that collects their results.

## Current model status

- The Deepfake adapter and baseline model-loading path are present, but trained weights are not included.
- The Phishing pipeline has feature extraction and heuristic checks; a trained model adapter still needs to be integrated.
- Full Scan can run both branches. Calibrated Fusion is disabled until both real model outputs and validation metadata are available.
- Model weights and local environment files are excluded from ordinary Git commits. Use the team's approved model storage or Git LFS for large weights.

## Start the backend

From PowerShell:

```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python -m uvicorn main:app --reload --port 8000
```

The API is available at `http://localhost:8000`; interactive docs are at `http://localhost:8000/docs`. Load the `extension/` directory as an unpacked extension in `chrome://extensions` and set its backend URL in the extension settings.

## Model integration and project handoff

- [Project overview and team handoff](PROJECT_OVERVIEW.md)
- [Backend architecture and API contracts](backend/ARCHITECTURE.md)
- [Deepfake model adapter guide](moduleDeepfake/MODEL_ADAPTER_GUIDE.md)
- [Phishing model adapter guide](modulePhishing/MODEL_ADAPTER_GUIDE.md)

The notebooks under `moduleDeepfake/` and `modulePhishing/` are retained as model-development references. Do not assume a notebook model is wired into the running backend until its adapter, preprocessing, labels, and output contract are integrated.
