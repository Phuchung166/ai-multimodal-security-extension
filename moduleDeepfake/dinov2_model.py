"""Loader for the selected DINOv2 ViT-B/14 + multi-scale block-DCT model.

The graph and custom layers match cell 5 of ``deepfake-final.ipynb``. TensorFlow,
Keras and KerasHub are imported lazily so metadata checks and API unit tests do
not need to initialize the large model runtime.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _custom_objects() -> dict[str, Any]:
    import keras
    import numpy as np
    import tensorflow as tf

    @keras.saving.register_keras_serializable(package="DeepfakeSelective")
    class DINOV2ImageConverterCompat(keras.layers.Layer):
        """TensorFlow-only equivalent of the checkpoint's image converter.

        KerasHub currently guards this image-only layer behind tensorflow-text,
        although the saved DINOv2 graph only needs resize/scale/offset ops. This
        implementation mirrors the serialized converter config so inference can
        also run in the project's native Windows environment.
        """

        def __init__(self, image_size=None, scale=None, offset=None,
                     interpolation="bilinear", antialias=False,
                     crop_to_aspect_ratio=False, pad_to_aspect_ratio=False,
                     bounding_box_format="yxyx", **kwargs):
            super().__init__(**kwargs)
            self.image_size = tuple(int(value) for value in image_size) if image_size else None
            self.scale = tuple(float(value) for value in scale) if isinstance(scale, (list, tuple)) else scale
            self.offset = tuple(float(value) for value in offset) if isinstance(offset, (list, tuple)) else offset
            self.interpolation = str(interpolation)
            self.antialias = bool(antialias)
            self.crop_to_aspect_ratio = bool(crop_to_aspect_ratio)
            self.pad_to_aspect_ratio = bool(pad_to_aspect_ratio)
            self.bounding_box_format = bounding_box_format
            if self.crop_to_aspect_ratio or self.pad_to_aspect_ratio:
                raise ValueError("This checkpoint uses aspect-ratio-preserving options disabled.")

        def call(self, inputs):
            images = tf.cast(inputs, tf.float32)
            if self.image_size is not None:
                images = tf.image.resize(
                    images, self.image_size, method=self.interpolation, antialias=self.antialias,
                )
            if self.scale is not None:
                images = images * tf.cast(self.scale, images.dtype)
            if self.offset is not None:
                images = images + tf.cast(self.offset, images.dtype)
            return images

        def compute_output_shape(self, input_shape):
            if self.image_size is None:
                return input_shape
            return (input_shape[0], self.image_size[0], self.image_size[1], input_shape[-1])

        def get_config(self):
            return {
                **super().get_config(),
                "image_size": list(self.image_size) if self.image_size is not None else None,
                "scale": list(self.scale) if isinstance(self.scale, tuple) else self.scale,
                "offset": list(self.offset) if isinstance(self.offset, tuple) else self.offset,
                "interpolation": self.interpolation,
                "antialias": self.antialias,
                "crop_to_aspect_ratio": self.crop_to_aspect_ratio,
                "pad_to_aspect_ratio": self.pad_to_aspect_ratio,
                "bounding_box_format": self.bounding_box_format,
            }

    @keras.saving.register_keras_serializable(package="DeepfakeSelective")
    class SpatialInput(keras.layers.Layer):
        def __init__(self, backbone_tag, **kwargs):
            super().__init__(**kwargs)
            self.backbone_tag = str(backbone_tag)

        def call(self, inputs):
            size = {"xception": 299, "resnet50": 224, "dinov2": 224}[self.backbone_tag]
            pixels = tf.image.resize(tf.cast(inputs, tf.float32), [size, size], method="bilinear", antialias=True)
            if self.backbone_tag == "xception":
                return keras.applications.xception.preprocess_input(pixels)
            if self.backbone_tag == "resnet50":
                return keras.applications.resnet50.preprocess_input(pixels)
            return pixels

        def get_config(self):
            return {**super().get_config(), "backbone_tag": self.backbone_tag}

    @keras.saving.register_keras_serializable(package="DeepfakeSelective")
    class BlockDCT(keras.layers.Layer):
        def __init__(self, block_size=8, **kwargs):
            super().__init__(**kwargs)
            self.block_size = int(block_size)
            positions = np.arange(self.block_size, dtype=np.float32)
            frequencies = positions[:, None]
            basis = np.sqrt(2.0 / self.block_size) * np.cos(
                np.pi * (2.0 * positions + 1.0) * frequencies / (2.0 * self.block_size)
            )
            basis[0] /= np.sqrt(2.0)
            self.basis = tf.constant(basis, dtype=tf.float32)

        def call(self, inputs):
            gray = tf.image.rgb_to_grayscale(tf.cast(inputs, tf.float32) / 255.0)
            shape = tf.shape(gray)
            pad_h = tf.math.floormod(-shape[1], self.block_size)
            pad_w = tf.math.floormod(-shape[2], self.block_size)
            gray = tf.pad(gray, [[0, 0], [0, pad_h], [0, pad_w], [0, 0]], mode="REFLECT")
            patches = tf.image.extract_patches(
                gray, sizes=[1, self.block_size, self.block_size, 1],
                strides=[1, self.block_size, self.block_size, 1], rates=[1, 1, 1, 1], padding="VALID",
            )
            shape = tf.shape(patches)
            blocks = tf.reshape(patches, [shape[0], shape[1], shape[2], self.block_size, self.block_size])
            coefficients = tf.matmul(tf.matmul(self.basis, blocks), self.basis, transpose_b=True)
            return tf.reshape(coefficients, shape)

        def compute_output_shape(self, input_shape):
            height = None if input_shape[1] is None else (input_shape[1] + self.block_size - 1) // self.block_size
            width = None if input_shape[2] is None else (input_shape[2] + self.block_size - 1) // self.block_size
            return (input_shape[0], height, width, self.block_size ** 2)

        def get_config(self):
            return {**super().get_config(), "block_size": self.block_size}

    @keras.saving.register_keras_serializable(package="DeepfakeSelective")
    class FrequencyMap(keras.layers.Layer):
        def __init__(self, block_size=8, log_scale=16.0, **kwargs):
            super().__init__(**kwargs)
            self.block_size = int(block_size)
            self.log_scale = float(log_scale)
            vertical, horizontal = np.meshgrid(
                np.arange(self.block_size), np.arange(self.block_size), indexing="ij"
            )
            radius = ((vertical + horizontal) / (2.0 * (self.block_size - 1))).reshape(-1)
            masks = [(radius > 0) & (radius <= 0.25), (radius > 0.25) & (radius <= 0.5), radius > 0.5]
            self.band_matrix = tf.constant(
                np.stack([mask / max(mask.sum(), 1) for mask in masks], axis=1), dtype=tf.float32
            )

        def call(self, inputs):
            magnitude = tf.math.log1p(self.log_scale * tf.abs(tf.cast(inputs, tf.float32)))
            bands = tf.matmul(magnitude, self.band_matrix)
            return tf.concat([magnitude[..., 1:], bands], axis=-1)

        def get_config(self):
            return {**super().get_config(), "block_size": self.block_size, "log_scale": self.log_scale}

    @keras.saving.register_keras_serializable(package="DeepfakeSelective")
    class BandQuality(keras.layers.Layer):
        def call(self, inputs):
            bands = tf.cast(inputs[..., -3:], tf.float32)
            mean, variance = tf.nn.moments(bands, axes=[1, 2])
            return tf.concat([mean, tf.sqrt(variance + 1e-6)], axis=-1)

    @keras.saving.register_keras_serializable(package="DeepfakeSelective")
    class ImageQuality(keras.layers.Layer):
        def call(self, inputs):
            pixels = tf.cast(inputs, tf.float32) / 255.0
            gray = tf.image.rgb_to_grayscale(pixels)
            edges = tf.image.sobel_edges(gray)
            edge_mag = tf.sqrt(tf.reduce_sum(tf.square(edges), axis=-1) + 1e-8)
            gray_mean, gray_var = tf.nn.moments(gray, axes=[1, 2, 3])
            edge_mean, edge_var = tf.nn.moments(edge_mag, axes=[1, 2, 3])
            clipped = tf.reduce_mean(tf.cast((pixels < 0.01) | (pixels > 0.99), tf.float32), axis=[1, 2, 3])
            return tf.stack([
                gray_mean, tf.sqrt(gray_var + 1e-6), edge_mean,
                tf.sqrt(edge_var + 1e-6), clipped,
            ], axis=-1)

    @keras.saving.register_keras_serializable(package="DeepfakeSelective")
    class ProbabilityToLogit(keras.layers.Layer):
        def call(self, inputs):
            probability = tf.clip_by_value(tf.cast(inputs, tf.float32), 1e-6, 1.0 - 1e-6)
            return tf.math.log(probability / (1.0 - probability))

    return {
        "DeepfakeSelective>SpatialInput": SpatialInput,
        "DeepfakeSelective>BlockDCT": BlockDCT,
        "DeepfakeSelective>FrequencyMap": FrequencyMap,
        "DeepfakeSelective>BandQuality": BandQuality,
        "DeepfakeSelective>ImageQuality": ImageQuality,
        "DeepfakeSelective>ProbabilityToLogit": ProbabilityToLogit,
        "SpatialInput": SpatialInput,
        "BlockDCT": BlockDCT,
        "FrequencyMap": FrequencyMap,
        "BandQuality": BandQuality,
        "ImageQuality": ImageQuality,
        "ProbabilityToLogit": ProbabilityToLogit,
        # The saved DINOv2 preset uses this image-only layer. The compatibility
        # implementation avoids KerasHub's unrelated tensorflow-text guard.
        "keras_hub>DINOV2ImageConverter": DINOV2ImageConverterCompat,
        "DINOV2ImageConverter": DINOV2ImageConverterCompat,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_connected_gradcam_graph(model, keras):
    """Re-call the loaded top-level layers to expose connected branch maps.

    In the saved Keras 3 graph, selecting the nested DINOv2 output directly
    creates a model that builds successfully but raises ``KeyError`` at call
    time. Re-calling the existing layers in topological order creates fresh,
    connected graph nodes while reusing the checkpoint's exact layer weights.
    """
    def history_key(tensor):
        history = tensor._keras_history
        operation = getattr(history, "operation", history[0])
        node_index = getattr(history, "node_index", history[1])
        tensor_index = getattr(history, "tensor_index", history[2])
        return operation.name, node_index, tensor_index

    def unwrap_single(value):
        if isinstance(value, (tuple, list)) and len(value) == 1:
            return value[0]
        return value

    tensor_map = {}
    by_layer_name = {}

    def remap(value):
        if hasattr(value, "_keras_history"):
            key = history_key(value)
            if key not in tensor_map:
                raise KeyError(f"No rebuilt tensor is available for {key!r}.")
            return tensor_map[key]
        if isinstance(value, tuple):
            return tuple(remap(item) for item in value)
        if isinstance(value, list):
            return [remap(item) for item in value]
        if isinstance(value, dict):
            return {key: remap(item) for key, item in value.items()}
        return value

    def record(original, rebuilt):
        original = unwrap_single(original)
        rebuilt = unwrap_single(rebuilt)
        if hasattr(original, "_keras_history"):
            tensor_map[history_key(original)] = rebuilt
        elif isinstance(original, (tuple, list)) and isinstance(rebuilt, (tuple, list)):
            for original_item, rebuilt_item in zip(original, rebuilt):
                record(original_item, rebuilt_item)
        elif isinstance(original, dict) and isinstance(rebuilt, dict):
            for key in original:
                record(original[key], rebuilt[key])

    original_input = model.inputs[0]
    gradcam_input = keras.Input(
        shape=tuple(original_input.shape[1:]), dtype=original_input.dtype, name="gradcam_input"
    )
    tensor_map[history_key(original_input)] = gradcam_input

    for layer in model.layers:
        if isinstance(layer, keras.layers.InputLayer):
            continue
        if not layer._inbound_nodes:
            continue
        node = layer._inbound_nodes[0]
        rebuilt = layer(*remap(node.arguments.args), **remap(node.arguments.kwargs))
        record(node.output_tensors, rebuilt)
        by_layer_name[layer.name] = rebuilt

    required = ("dinov2", "dct8_context", "dct16_context", "fused_logit")
    missing = [name for name in required if name not in by_layer_name]
    if missing:
        raise ValueError(f"Grad-CAM graph is missing model layers: {missing!r}")
    return keras.Model(
        gradcam_input,
        [by_layer_name[name] for name in required],
        name="dinov2_dct_multibranch_gradcam",
    )


def load_dinov2_checkpoint(path: str | Path):
    """Load the trained model and build a multi-branch Grad-CAM graph."""
    checkpoint = Path(path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"DINOv2 checkpoint not found: {checkpoint}")

    provenance_path = checkpoint.with_suffix(".json")
    provenance = {}
    if provenance_path.is_file():
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        expected = provenance.get("checkpoint_sha256")
        if expected:
            actual = _sha256(checkpoint)
            if actual.casefold() != str(expected).casefold():
                raise ValueError("DINOv2 checkpoint SHA-256 does not match its provenance file.")
            provenance["verified_sha256"] = actual

    # Import KerasHub first so its serialized DINOv2 converter/backbone classes
    # are registered before Keras reconstructs the .keras archive.
    import keras
    import keras_hub  # noqa: F401

    custom_objects = _custom_objects()
    converter_key = "keras_hub>DINOV2ImageConverter"
    global_objects = keras.saving.get_custom_objects()
    previous_converter = global_objects.get(converter_key)
    # Keras may resolve an already registered KerasHub class ahead of the
    # custom_objects mapping. Temporarily override that registry entry while
    # deserializing; the compatibility layer implements the saved image ops.
    global_objects[converter_key] = custom_objects[converter_key]
    try:
        model = keras.models.load_model(
            str(checkpoint), custom_objects=custom_objects, compile=False, safe_mode=True,
        )
    finally:
        if previous_converter is None:
            global_objects.pop(converter_key, None)
        else:
            global_objects[converter_key] = previous_converter
    input_shape = model.input_shape
    if tuple(input_shape) != (None, 380, 380, 3):
        raise ValueError(f"Unexpected DINOv2 input shape: {input_shape!r}; expected (None, 380, 380, 3).")
    if not isinstance(model.output, dict) or "fused" not in model.output:
        raise ValueError("DINOv2 checkpoint must expose the fused output dictionary key.")

    gradcam_model = None
    gradcam_error = None
    try:
        gradcam_model = _build_connected_gradcam_graph(model, keras)
    except Exception as error:
        gradcam_error = str(error)[:220]
    return model, gradcam_model, provenance, gradcam_error
