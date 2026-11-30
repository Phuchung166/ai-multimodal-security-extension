# Phishing module

Load `PhishingRuntime(bundle_path, device="cpu")` from `phishing_runtime.py`.
Call `analyze(url, html=None)`; no network fetch or JavaScript execution occurs. Missing HTML uses the separately calibrated URL fallback. `include_embedding=True` returns the fixed Cross-Attention representation (128 dimensions by default) for future Deepfake integration, independently of the selected classifier. The experiment includes a static DOM tree GNN with directional parent/child mean aggregation and statistics-only controls. Joint Deepfake fusion and the browser extension are separate integration work.

`explain(url, html)` uses exact linear contributions, TreeSHAP, or neural text Integrated Gradients, depending on the selected classifier; late averaging provides conditional text-removal sensitivity. Probability calibration refers to the curated source cohort, not real traffic prevalence.

Only load the generated bundle from your own training run; its files are checked against manifest hashes before deserialization. Use the recorded package environment.
