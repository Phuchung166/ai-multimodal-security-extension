"""Inference-only builder for the selected Xception + block-DCT checkpoint.

The layer math and graph below mirror ``notebooks/frequency_v2_core.py``
(``block-dct-gated-residual-v2.1``).  Keeping this small copy beside the
weights lets the extension backend load the selected .weights.h5 file without
depending on the training notebook being on PYTHONPATH.
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf
import keras


BACKBONE_SIZE = 299
CROP_SIZE = 380
PROJECTION_DIM = 256


@keras.saving.register_keras_serializable(package="FrequencyV2")
class SpatialInput(keras.layers.Layer):
    def call(self, inputs):
        resized = tf.image.resize(tf.cast(inputs, tf.float32), [BACKBONE_SIZE, BACKBONE_SIZE], method="bilinear")
        return keras.applications.xception.preprocess_input(resized)


@keras.saving.register_keras_serializable(package="FrequencyV2")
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
        luminance = tf.image.rgb_to_grayscale(tf.cast(inputs, tf.float32) / 255.0)
        shape = tf.shape(luminance)
        pad_height = tf.math.floormod(-shape[1], self.block_size)
        pad_width = tf.math.floormod(-shape[2], self.block_size)
        luminance = tf.pad(luminance, [[0, 0], [0, pad_height], [0, pad_width], [0, 0]], mode="REFLECT")
        patches = tf.image.extract_patches(
            luminance, sizes=[1, self.block_size, self.block_size, 1],
            strides=[1, self.block_size, self.block_size, 1], rates=[1, 1, 1, 1], padding="VALID",
        )
        patch_shape = tf.shape(patches)
        blocks = tf.reshape(patches, [patch_shape[0], patch_shape[1], patch_shape[2], self.block_size, self.block_size])
        coefficients = tf.matmul(tf.matmul(self.basis, blocks), self.basis, transpose_b=True)
        return tf.reshape(coefficients, patch_shape)

    def compute_output_shape(self, input_shape):
        height = None if input_shape[1] is None else (input_shape[1] + self.block_size - 1) // self.block_size
        width = None if input_shape[2] is None else (input_shape[2] + self.block_size - 1) // self.block_size
        return (input_shape[0], height, width, self.block_size ** 2)

    def get_config(self):
        return {**super().get_config(), "block_size": self.block_size}


@keras.saving.register_keras_serializable(package="FrequencyV2")
class FrequencyBands(keras.layers.Layer):
    def __init__(self, block_size=8, log_scale=16.0, **kwargs):
        super().__init__(**kwargs)
        self.block_size = int(block_size)
        self.log_scale = float(log_scale)
        vertical, horizontal = np.meshgrid(np.arange(block_size), np.arange(block_size), indexing="ij")
        radius = ((vertical + horizontal) / (2.0 * (block_size - 1))).reshape(-1)
        masks = [(radius > 0) & (radius <= 0.25), (radius > 0.25) & (radius <= 0.5), radius > 0.5]
        self.band_matrix = tf.constant(np.stack([mask / mask.sum() for mask in masks], axis=1), tf.float32)

    def call(self, inputs):
        magnitude = tf.math.log1p(self.log_scale * tf.abs(tf.cast(inputs, tf.float32)))
        band_energy = tf.matmul(magnitude, self.band_matrix)
        return tf.concat([magnitude[..., 1:], band_energy], axis=-1)

    def get_config(self):
        return {**super().get_config(), "block_size": self.block_size, "log_scale": self.log_scale}


def _build_baseline():
    inputs = keras.Input((BACKBONE_SIZE, BACKBONE_SIZE, 3), name="rgb_0_255")
    augmentation = keras.Sequential([
        keras.layers.RandomFlip("horizontal"), keras.layers.RandomRotation(0.025), keras.layers.RandomZoom(0.06),
    ], name="train_augmentation")
    features = keras.applications.xception.preprocess_input(augmentation(inputs))
    backbone = keras.applications.Xception(include_top=False, weights=None,
                                           input_shape=(BACKBONE_SIZE, BACKBONE_SIZE, 3))
    backbone.trainable = False
    features = backbone(features, training=False)
    features = keras.layers.GlobalAveragePooling2D()(features)
    features = keras.layers.Dropout(0.35)(features)
    outputs = keras.layers.Dense(1, activation="sigmoid", dtype="float32")(features)
    model = keras.Model(inputs, outputs, name="xception")
    model._deepfake_backbone = backbone
    return model


def build_selected_model(weights_path: str):
    """Build the selected graph and load its complete trained checkpoint."""
    baseline = _build_baseline()
    inputs = keras.Input((CROP_SIZE, CROP_SIZE, 3), name="cached_rgb_0_255")
    backbone = baseline._deepfake_backbone
    backbone.trainable = False
    spatial_map = backbone(SpatialInput(name="spatial_input")(inputs), training=False)
    spatial_vector = keras.layers.GlobalAveragePooling2D(name="spatial_pool")(spatial_map)
    base_logit_layer = keras.layers.Dense(1, dtype="float32", trainable=False, name="baseline_logit")
    base_logit = base_logit_layer(spatial_vector)
    spatial = keras.layers.Dense(PROJECTION_DIM, activation="gelu", name="spatial_projection")(spatial_vector)
    spatial = keras.layers.LayerNormalization(name="spatial_norm")(spatial)
    frequency_vectors = []
    for block_size in [8, 16]:
        prefix = f"dct{block_size}"
        coefficients = BlockDCT(block_size, name=f"{prefix}_coefficients")(inputs)
        features = FrequencyBands(block_size, name=f"{prefix}_bands")(coefficients)
        energies = keras.layers.GlobalAveragePooling2D(name=f"{prefix}_statistics")(features)
        features = keras.layers.Conv2D(32, 1, activation="gelu", name=f"{prefix}_mix")(features)
        features = keras.layers.Conv2D(48, 3, strides=2, padding="same", activation="gelu", name=f"{prefix}_local")(features)
        features = keras.layers.Conv2D(64, 3, strides=2, padding="same", activation="gelu", name=f"{prefix}_context")(features)
        frequency_vectors.extend([keras.layers.GlobalAveragePooling2D(name=f"{prefix}_pool")(features), energies])
    frequency = keras.layers.Concatenate(name="frequency_features")(frequency_vectors)
    frequency = keras.layers.Dense(PROJECTION_DIM, activation="gelu", name="frequency_projection")(frequency)
    frequency = keras.layers.LayerNormalization(name="frequency_norm")(frequency)
    gate_input = keras.layers.Concatenate(name="gate_input")([spatial, frequency])
    gate = keras.layers.Dense(PROJECTION_DIM, activation="sigmoid", name="frequency_gate")(gate_input)
    difference = keras.layers.Subtract()([frequency, spatial])
    mixed = keras.layers.Add(name="gated_features")([spatial, keras.layers.Multiply()([gate, difference])])
    auxiliary = keras.layers.Dense(1, activation="sigmoid", dtype="float32", name="frequency")(frequency)
    mixed = keras.layers.Dropout(0.2, name="residual_dropout")(mixed)
    correction = keras.layers.Dense(1, kernel_initializer="zeros", bias_initializer="zeros",
                                    dtype="float32", name="residual_logit")(mixed)
    logits = keras.layers.Add(name="fused_logit")([base_logit, correction])
    fused = keras.layers.Activation("sigmoid", dtype="float32", name="fused")(logits)
    model = keras.Model(inputs, {"fused": fused, "frequency": auxiliary}, name="xception_frequency_v2")
    base_logit_layer.set_weights(baseline.layers[-1].get_weights())
    model.load_weights(str(weights_path))
    model._gradcam_model = keras.Model(inputs, [spatial_map, fused], name="xception_frequency_v2_gradcam")
    return model
