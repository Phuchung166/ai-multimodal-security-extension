"""Export the selected Keras checkpoint as a standalone ONNX inference model.

Run from the repository root after installing ``backend/requirements.txt`` and
``moduleDeepfake/requirements-export.txt``. The exporter compares the Keras
and ONNX outputs before replacing the runtime artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rewrite_tf2onnx_ops(model, onnx):
    """Replace TF ops that ONNX Runtime represents with standard primitives."""
    from onnx import helper
    from onnx import numpy_helper

    replacements = []
    rewritten = []
    one_name = "deepfake_export_one_float32"
    model.graph.initializer.append(
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name=one_name)
    )
    for index, node in enumerate(model.graph.node):
        if node.domain in ("", "ai.onnx") and node.op_type == "Erfc":
            source, target = node.input[0], node.output[0]
            erf_value = f"deepfake_export_erf_{index}"
            rewritten.extend([
                helper.make_node("Erf", [source], [erf_value], name=f"{node.name}_erf"),
                helper.make_node("Sub", [one_name, erf_value], [target], name=f"{node.name}_erfc"),
            ])
            replacements.append("Erfc -> 1 - Erf")
        elif node.domain in ("", "ai.onnx") and node.op_type == "Log1p":
            source, target = node.input[0], node.output[0]
            shifted = f"deepfake_export_log1p_input_{index}"
            rewritten.extend([
                helper.make_node("Add", [one_name, source], [shifted], name=f"{node.name}_add_one"),
                helper.make_node("Log", [shifted], [target], name=f"{node.name}_log"),
            ])
            replacements.append("Log1p -> Log(1 + x)")
        else:
            rewritten.append(node)
    model.graph.ClearField("node")
    model.graph.node.extend(rewritten)
    return replacements


def freeze_dct_inputs(model, onnx):
    """Turn captured DCT constants into ONNX initializers, not request inputs."""
    from onnx import numpy_helper

    def dct_basis(size: int) -> np.ndarray:
        positions = np.arange(size, dtype=np.float32)
        frequencies = positions[:, None]
        basis = np.sqrt(2.0 / size) * np.cos(
            np.pi * (2.0 * positions + 1.0) * frequencies / (2.0 * size)
        )
        basis[0] /= np.sqrt(2.0)
        return basis.astype(np.float32)

    def frequency_bands(size: int) -> np.ndarray:
        vertical, horizontal = np.meshgrid(
            np.arange(size), np.arange(size), indexing="ij"
        )
        radius = ((vertical + horizontal) / (2.0 * (size - 1))).reshape(-1)
        masks = [
            (radius > 0) & (radius <= 0.25),
            (radius > 0.25) & (radius <= 0.5),
            radius > 0.5,
        ]
        return np.stack([mask / mask.sum() for mask in masks], axis=1).astype(np.float32)

    replacements = {}
    for value in model.graph.input:
        name = value.name
        if "dct8_coefficients" in name:
            replacements[name] = dct_basis(8)
        elif "dct16_coefficients" in name:
            replacements[name] = dct_basis(16)
        elif "dct8_bands" in name:
            replacements[name] = frequency_bands(8)
        elif "dct16_bands" in name:
            replacements[name] = frequency_bands(16)

    if not replacements:
        return []
    for name, value in replacements.items():
        model.graph.initializer.append(numpy_helper.from_array(value, name=name))
    kept_inputs = [item for item in model.graph.input if item.name not in replacements]
    model.graph.ClearField("input")
    model.graph.input.extend(kept_inputs)
    return sorted(replacements)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        type=Path,
        default=ROOT / "moduleDeepfake" / "weights" / "xception_frequency_v2_selected.weights.h5",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "moduleDeepfake" / "weights" / "xception_frequency_v2_selected.onnx",
    )
    args = parser.parse_args()
    weights = args.weights.resolve()
    output = args.output.resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Selected checkpoint not found: {weights}")

    import keras
    import onnx
    import onnxruntime as ort
    import tensorflow as tf

    from moduleDeepfake.frequency_model import build_selected_model

    started = time.perf_counter()
    training_graph = build_selected_model(str(weights))
    serving_graph = keras.Model(
        inputs=training_graph.inputs,
        outputs=training_graph.get_layer("fused").output,
        name="xception_frequency_v2_serving",
    )
    sample = np.random.default_rng(42).uniform(
        0, 255, size=(1, 380, 380, 3)
    ).astype(np.float32)
    keras_score = np.asarray(serving_graph(sample, training=False), dtype=np.float32)

    output.parent.mkdir(parents=True, exist_ok=True)
    candidate = output.with_name(f"{output.stem}.candidate.onnx")
    input_name = serving_graph.inputs[0].name.split(":", 1)[0]
    serving_graph.export(
        str(candidate),
        format="onnx",
        verbose=False,
        input_signature=[
            tf.TensorSpec((1, 380, 380, 3), tf.float32, name=input_name)
        ],
    )
    onnx_model = onnx.load(str(candidate))
    op_rewrites = rewrite_tf2onnx_ops(onnx_model, onnx)
    frozen_constants = freeze_dct_inputs(onnx_model, onnx)
    onnx.save(onnx_model, str(candidate))
    onnx.checker.check_model(str(candidate), full_check=True)
    session = ort.InferenceSession(
        str(candidate), providers=["CPUExecutionProvider"]
    )
    onnx_input = session.get_inputs()[0].name
    onnx_output = session.get_outputs()[0].name
    onnx_score = np.asarray(
        session.run([onnx_output], {onnx_input: sample})[0], dtype=np.float32
    )
    max_abs_diff = float(np.max(np.abs(keras_score - onnx_score)))
    if not np.allclose(keras_score, onnx_score, atol=1e-4, rtol=1e-4):
        candidate.unlink(missing_ok=True)
        raise RuntimeError(
            "ONNX parity check failed: "
            f"Keras={keras_score.reshape(-1).tolist()}, "
            f"ONNX={onnx_score.reshape(-1).tolist()}, max_abs_diff={max_abs_diff}"
        )

    candidate.replace(output)
    metadata = {
        "format": "ONNX",
        "runtime": "ONNX Runtime",
        "provider_checked": "CPUExecutionProvider",
        "source_weights": str(weights.relative_to(ROOT)),
        "source_weights_sha256": sha256(weights),
        "onnx_model": str(output.relative_to(ROOT)),
        "onnx_model_sha256": sha256(output),
        "input_name": onnx_input,
        "input_shape": [1, 380, 380, 3],
        "output_name": onnx_output,
        "onnx_op_rewrites": op_rewrites,
        "frozen_dct_constants": frozen_constants,
        "parity_probe": {
            "seed": 42,
            "kind": "uniform RGB tensor, not an evaluation image",
            "keras_score": float(keras_score.reshape(-1)[0]),
            "onnx_score": float(onnx_score.reshape(-1)[0]),
            "max_abs_diff": max_abs_diff,
            "tolerance": {"atol": 1e-4, "rtol": 1e-4},
        },
        "export_seconds": round(time.perf_counter() - started, 3),
    }
    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
