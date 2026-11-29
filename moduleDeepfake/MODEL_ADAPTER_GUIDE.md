# Model integration location

Place the supplied Deepfake model configuration, architecture support, weights, model-specific preprocessing and metadata in this existing module directory. The default backend adapter looks for weights in `weights/`, and can be replaced through `DEEPFAKE_ADAPTER` without changing the data pipeline, API or extension. See `../backend/ARCHITECTURE.md`.
