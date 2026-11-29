"""
DeepGuard AI — Model Loader
Tải Keras model đã train từ notebook (Xception / ResNet50 / EfficientNet-B4)
"""
import logging
from pathlib import Path
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)

# Global model cache — chỉ load 1 lần
_model = None
_model_tag: str = ""
_model_version: str = "unknown"


def _build_baseline_model(tag: str):
    """
    Dựng lại kiến trúc baseline model giống hệt notebook.
    Phải khớp với hàm build_legacy_baseline() trong notebook.
    """
    import keras
    from config import get_settings
    settings = get_settings()

    size = settings.backbone_sizes.get(tag, 299)

    inputs = keras.Input((size, size, 3), name="rgb_0_255")

    # Augmentation (chỉ dùng khi training, inference mode=False)
    augmentation = keras.Sequential([
        keras.layers.RandomFlip("horizontal"),
        keras.layers.RandomRotation(0.025),
        keras.layers.RandomZoom(0.06),
    ], name="train_augmentation")

    features = augmentation(inputs)

    if tag == "xception":
        import keras.applications.xception as preproc_module
        application = keras.applications.Xception
    elif tag == "resnet50":
        import keras.applications.resnet50 as preproc_module
        application = keras.applications.ResNet50
    elif tag == "efficientnet_b4":
        import keras.applications.efficientnet as preproc_module
        application = keras.applications.EfficientNetB4
    elif tag == "mobilenetv3_large":
        import keras.applications.mobilenet_v3 as preproc_module
        application = keras.applications.MobileNetV3Large
    else:
        raise ValueError(f"Unknown model tag: {tag}")

    features = preproc_module.preprocess_input(features)
    backbone = application(include_top=False, weights=None, input_shape=(size, size, 3))
    backbone.trainable = False

    features = backbone(features, training=False)
    features = keras.layers.GlobalAveragePooling2D()(features)
    features = keras.layers.Dropout(0.35)(features)
    outputs = keras.layers.Dense(1, activation="sigmoid", dtype="float32")(features)

    model = keras.Model(inputs, outputs, name=tag)
    return model


def load_model(weights_path: Path, tag: str):
    """
    Load model từ file weights (.weights.h5).
    Trả về keras Model hoặc None nếu thất bại.
    """
    global _model, _model_tag, _model_version

    if _model is not None and _model_tag == tag:
        logger.info(f"[ModelLoader] Cache hit: {tag}")
        return _model

    try:
        logger.info(f"[ModelLoader] Loading {tag} from {weights_path}...")
        model = _build_baseline_model(tag)
        model.load_weights(str(weights_path))
        _model = model
        _model_tag = tag
        _model_version = f"{tag}-FF++C23-v1"
        logger.info(f"[ModelLoader] ✓ Model loaded: {_model_version}")
        return model
    except Exception as e:
        logger.error(f"[ModelLoader] ✗ Failed to load model: {e}")
        return None


def get_loaded_model():
    """Trả về model đang được cache (None nếu chưa load)."""
    return _model


def get_model_version() -> str:
    return _model_version or "unknown"


def predict_batch(model, images: list[np.ndarray]) -> list[float]:
    """
    Chạy inference trên batch ảnh.
    images: list of np.ndarray shape (H, W, 3), giá trị pixel 0-255 uint8.
    Trả về list float score trong [0, 1].
    """
    import numpy as np

    if not images:
        return []

    from config import get_settings
    settings = get_settings()
    size = settings.model_input_size

    # Resize về đúng kích thước model
    import cv2
    batch = []
    for img in images:
        resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
        batch.append(resized.astype(np.float32))

    batch_array = np.stack(batch, axis=0)  # (N, H, W, 3)

    preds = model.predict(batch_array, verbose=0)  # (N, 1)
    return [float(p[0]) for p in preds]
