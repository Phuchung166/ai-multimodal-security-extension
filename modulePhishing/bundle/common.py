"""Shared preprocessing, metrics and the dataset contract."""

from pathlib import Path
import csv
import gzip
import hashlib
import json
import math
import random
import re
import string
import time
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    auc,
)

URL_VOCAB = {b: b + 2 for b in range(256)}
SPLITS = ("train", "validation", "calibration")


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(canonical(value) + "\n", encoding="utf-8")
    temp.replace(path)


def read_jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def find_source(expected, explicit=None):
    if explicit:
        candidates = [Path(explicit)]
    else:
        inputs = Path("/kaggle/input")
        candidates = (
            sorted({p.parent for p in inputs.rglob("READY.json")})
            if inputs.exists()
            else []
        )
    matches = []
    for folder in candidates:
        path = folder / "READY.json"
        if path.is_file():
            ready = json.loads(path.read_text())
            if ready.get("completed") and ready.get("dataset_id") == expected:
                matches.append(folder.resolve())
    if not matches:
        raise RuntimeError(
            "Add Input: Output dataset chính đã chạy hoàn tất (phishing_main_dataset_v3). Không dùng Output 05–07."
        )
    return matches[0]


def verified_path(root, relative, ready):
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Invalid relative data path")
    expected = ready["files"].get(relative)
    if not expected or not path.is_file() or sha(path) != expected:
        raise RuntimeError("Dataset integrity mismatch: " + relative)
    return path


def validate_rows(rows, split, config):
    if not rows or set(int(r["y"]) for r in rows) != {0, 1}:
        raise ValueError("Missing class: " + split)
    ids = [r["row_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate row IDs: " + split)
    for row in rows:
        if row["split"] != split:
            raise ValueError("Wrong stored split")
        date = str(row["date"])
        valid = (
            date <= config["train_end"]
            if split == "train"
            else (
                date >= config["holdout_start"]
                if split == "holdout"
                else config["validation_start"] <= date <= config["validation_end"]
            )
        )
        if not valid:
            raise ValueError("Temporal cohort mismatch")
        if not str(row["url"]).strip():
            raise ValueError("URL is required")


def check_disjoint(collections):
    fields = (
        "row_id",
        "group",
        "url_key",
        "domain_group",
        "html_hash",
        "text_hash",
        "short_text_dom_hash",
    )
    for field in fields:
        seen = {}
        for split, rows in collections.items():
            for row in rows:
                value = row.get(field)
                if value:
                    if value in seen and seen[value] != split:
                        raise ValueError("Split overlap: " + field)
                    seen[value] = split


def view_text(record, limit=6000):
    text = str(record.get("text") or "")
    priority = str(record.get("priority_text") or "")[:1500]
    budget = limit - len(priority) - (1 if priority else 0)
    if len(text) > budget:
        head = budget * 3 // 4
        text = text[:head] + text[-(budget - head) :]
    return (priority + "\n" + text).strip() if priority else text


def encode_url(url, length):
    text = str(url).encode("utf-8", errors="replace")
    if len(text) > length:
        head = length * 3 // 4
        text = text[:head] + text[-(length - head) :]
    ids = [URL_VOCAB.get(c, 1) for c in text]
    return ids + [0] * (length - len(ids))


def encode_text(texts, tokenizer, length):
    raw = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
    result, masks = [], []
    capacity = length - tokenizer.num_special_tokens_to_add(pair=False)
    for tokens in raw:
        if len(tokens) > capacity:
            head = capacity * 3 // 4
            tokens = tokens[:head] + tokens[-(capacity - head) :]
        ids = tokenizer.build_inputs_with_special_tokens(tokens)
        masks.append([1] * len(ids) + [0] * (length - len(ids)))
        result.append(ids + [tokenizer.pad_token_id] * (length - len(ids)))
    return np.asarray(result, dtype=np.int64), np.asarray(masks, dtype=np.int64)


def numeric_values(record, keys):
    source = {("url:" + k): v for k, v in record.get("url_numeric", {}).items()}
    source.update({("dom:" + k): v for k, v in record.get("numeric", {}).items()})
    values = np.asarray([source.get(k, 0.0) for k in keys], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite numerical input")
    return values


def fit_preprocess(rows):
    keys = sorted(
        {
            p + k
            for row in rows
            for p, name in [("url:", "url_numeric"), ("dom:", "numeric")]
            for k in row.get(name, {})
        }
    )
    x = np.stack([numeric_values(r, keys) for r in rows])
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-6] = 1.0
    return dict(
        keys=keys,
        mean=mean.tolist(),
        scale=scale.tolist(),
        dom_indices=[i for i, k in enumerate(keys) if k.startswith("dom:")],
    )


def numeric_matrix(rows, preprocess):
    x = np.stack([numeric_values(r, preprocess["keys"]) for r in rows])
    return np.clip(
        (x - np.asarray(preprocess["mean"])) / np.asarray(preprocess["scale"]), -10, 10
    ).astype("float32")


def availability(rows):
    return np.asarray(
        [
            [
                1.0,
                float(bool(view_text(r).strip())),
                float(bool(r.get("dom_available", False))),
            ]
            for r in rows
        ],
        dtype="float32",
    )


def sigmoid(x):
    from scipy.special import expit

    return expit(np.asarray(x, dtype=np.float64))


def fpr_threshold(y, probabilities, cap):
    negative = np.sort(np.asarray(probabilities)[np.asarray(y) == 0])[::-1]
    if not len(negative):
        raise ValueError("Threshold requires benign observations")
    allowed = min(int(math.floor(cap * len(negative))), len(negative) - 1)
    return float(np.nextafter(negative[allowed], np.inf))


def f1_threshold(y, probabilities):
    p, r, thresholds = precision_recall_curve(y, probabilities)
    scores = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(thresholds[np.flatnonzero(scores == scores.max())[-1]])


def metrics(y, probability, threshold):
    y, probability = np.asarray(y, dtype=int), np.asarray(probability, dtype=float)
    prediction = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    precision, recall, _ = precision_recall_curve(y, probability)
    fpr, tpr, _ = roc_curve(y, probability)
    fnr = 1 - tpr
    index = int(np.argmin(np.abs(fpr - fnr)))
    return dict(
        ap=float(average_precision_score(y, probability)),
        roc_auc=float(roc_auc_score(y, probability)),
        pr_auc_trapezoid=float(auc(recall, precision)),
        accuracy=float(accuracy_score(y, prediction)),
        precision=float(precision_score(y, prediction, zero_division=0)),
        recall=float(recall_score(y, prediction, zero_division=0)),
        f1=float(f1_score(y, prediction, zero_division=0)),
        fpr=float(fp / max(1, fp + tn)),
        eer_nearest=float((fpr[index] + fnr[index]) / 2),
        brier=float(brier_score_loss(y, probability)),
        log_loss=float(
            log_loss(y, np.clip(probability, 1e-8, 1 - 1e-8), labels=[0, 1])
        ),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
        threshold=float(threshold),
    )


def platt_fit(logits, y):
    from scipy.optimize import minimize

    z, y = np.asarray(logits, dtype=np.float64), np.asarray(y, dtype=np.float64)

    def objective(ab):
        a, b = ab
        p = sigmoid(a * z + b)
        loss = np.mean(np.logaddexp(0, a * z + b) - y * (a * z + b))
        gradient = np.array([np.mean((p - y) * z), np.mean(p - y)])
        return loss, gradient

    result = minimize(
        objective,
        np.array([1.0, 0.0]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.001, 100.0), (-50.0, 50.0)],
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError("Platt calibration failed: " + result.message)
    return dict(
        a=float(result.x[0]),
        b=float(result.x[1]),
        prior=float(y.mean()),
        method="positive-slope Platt",
    )


def apply_calibration(logits, calibration):
    return sigmoid(calibration["a"] * np.asarray(logits) + calibration["b"])


def calibration_partition(rows, minimum_per_class=30):
    part = np.asarray(
        [
            int(
                hashlib.sha256(("calibration-2026:" + r["group"]).encode()).hexdigest()[
                    :8
                ],
                16,
            )
            % 100
            < 60
            for r in rows
        ]
    )
    y = np.asarray([r["y"] for r in rows])
    for mask in (part, ~part):
        if min(int(((y == v) & mask).sum()) for v in (0, 1)) < minimum_per_class:
            raise ValueError("Calibration partition too small")
    return part


def seed_everything(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
