"""Inference shared by validation, holdout and the exported runtime."""

from pathlib import Path
import json
import joblib
import numpy as np
import torch
from common import (
    view_text,
    encode_text,
    encode_url,
    numeric_matrix,
    availability,
    sigmoid,
    apply_calibration,
)
from models import transformers_api, load_detector
from dom_graph import graph_arrays
from train_engine import collect


def arrays_from_rows(rows, tokenizer, preprocess, settings):
    tokens, attention = [], []
    for offset in range(0, len(rows), 256):
        ids, mask = encode_text(
            [view_text(r) for r in rows[offset : offset + 256]],
            tokenizer,
            settings["text_length"],
        )
        tokens.append(ids)
        attention.append(mask)
    numbers = numeric_matrix(rows, preprocess)
    return dict(
        url=np.asarray(
            [encode_url(r["url"], settings["url_length"]) for r in rows], dtype="int64"
        ),
        input_ids=np.concatenate(tokens),
        attention_mask=np.concatenate(attention),
        dom=numbers[:, preprocess["dom_indices"]],
        availability=availability(rows),
        labels=np.asarray([r.get("y", 0) for r in rows], dtype="float32"),
        **graph_arrays(rows, settings),
    )


def predict_spec(spec, root, rows, arrays, device, batch_size):
    root = Path(root)
    if spec["kind"] == "classical":
        return np.asarray(
            joblib.load(root / spec["path"]).logits(rows), dtype="float64"
        )
    if spec["kind"] == "neural":
        model, _ = load_detector(root / spec["path"], device)
        result = collect(model, arrays, device, batch_size)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return result
    if spec["kind"] == "late":
        scores = [
            sigmoid(predict_spec(part, root, rows, arrays, device, batch_size))
            for part in spec["components"]
        ]
        masks = arrays["availability"]
        p = (np.stack(scores, -1) * masks).sum(-1) / masks.sum(-1).clip(1)
        p = p.clip(1e-7, 1 - 1e-7)
        return np.log(p / (1 - p))
    raise ValueError(spec["kind"])
