"""Report data for the fixed test set and calibration threshold audit."""
import hashlib

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from common import apply_calibration, calibration_partition


def group_bootstrap(frame, anchor, cap, repeats, seed):
    """Paired percentile intervals, resampling groups within each source."""
    y = frame["label"].to_numpy()
    names = [name for name in frame if name.startswith("score_")]
    prepared = []
    for name in names:
        scores = frame[name].to_numpy()
        order = np.argsort(-scores, kind="stable")
        boundaries = np.r_[np.flatnonzero(np.diff(scores[order])), len(order) - 1]
        prepared.append((order, boundaries, y[order]))
    clusters, group_ids = np.unique(
        (frame["source"] + ":" + frame["group"]).to_numpy(dtype=str), return_inverse=True)
    strata = [np.flatnonzero(np.char.startswith(clusters, source + ":"))
              for source in frame["source"].unique()]
    rng = np.random.default_rng(seed)
    values = np.empty((repeats, len(names)))
    kept = 0
    for _ in range(repeats):
        sampled = np.concatenate([rng.choice(ids, len(ids), replace=True) for ids in strata])
        weight = np.bincount(sampled, minlength=len(clusters))[group_ids]
        positives = weight[y == 1].sum()
        negatives = weight[y == 0].sum()
        if not positives or not negatives:
            continue
        for j, (order, boundaries, positive) in enumerate(prepared):
            w = weight[order]
            tp = np.cumsum(w * positive)[boundaries]
            fp = np.cumsum(w * (1 - positive))[boundaries]
            values[kept, j] = tp[fp <= cap * negatives].max(initial=0) / positives
        kept += 1
    if kept == 0:
        raise ValueError("No valid two-class bootstrap replicates")
    anchor_idx = names.index("score_" + anchor)
    output = []
    for j, name in enumerate(names):
        interval = np.quantile(values[:kept, j], [.025, .975])
        delta = values[:kept, j] - values[:kept, anchor_idx]
        low, high = np.quantile(delta, [.025, .975])
        output.append(dict(model=name.removeprefix("score_"), reference=anchor,
                           ci_low=interval[0], ci_high=interval[1],
                           delta_ci_low=low, delta_ci_high=high, valid_draws=kept))
    return pd.DataFrame(output)


def threshold_counts(rows, cap):
    label = np.asarray([r["y"] for r in rows])
    source = np.asarray([r["source"] for r in rows])
    fit = calibration_partition(rows)
    output = []
    for name in (*sorted(set(source)), "pooled"):
        scope = source == name if name != "pooled" else np.ones(len(rows), dtype=bool)
        chosen = int((scope & ~fit & (label == 0)).sum())
        output.append(dict(source=name, benign_fit=int((scope & fit & (label == 0)).sum()),
                           benign_threshold=chosen, positive_threshold=int((scope & ~fit & (label == 1)).sum()),
                           global_fp_allowance=int(cap * chosen) if name == "pooled" else None,
                           fpr_step=1 / chosen if chosen else None))
    return pd.DataFrame(output)


def describe_cohort(parts, reports):
    rows = pd.DataFrame([
        dict(split=split, source=row["source"], label=row["y"],
             url_chars=len(row["url"]), text_chars=row.get("text_chars", len(row.get("text") or "")),
             text_truncated=bool(row.get("text_truncated")), has_dom=bool(row.get("dom_available")))
        for split, items in parts.items() for row in items
    ])
    (rows.groupby(["split", "source", "label"]).agg(
        n=("label", "size"), median_url_chars=("url_chars", "median"),
        median_text_chars=("text_chars", "median"), text_truncation_rate=("text_truncated", "mean"),
        dom_coverage=("has_dom", "mean")).reset_index().to_csv(reports / "cohort_eda.csv", index=False))


def write_diagnostics(rows, probabilities, locked, winner, comparison, reports, cap, repeats, seed):
    y = np.asarray([row["y"] for row in rows])
    frame = pd.DataFrame(dict(label=y, source=[r["source"] for r in rows],
                              group=[str(r["group"]) for r in rows]))
    for name in comparison:
        frame["score_" + name] = probabilities[name]
    group_bootstrap(frame, "tfidf_full", cap, repeats, seed).to_csv(
        reports / "test_tpr_bootstrap.csv", index=False)

    curves = []
    names = list(dict.fromkeys([winner, "tfidf_full", "stacking_oof"]))
    for name in names:
        p = probabilities[name]
        fpr, tpr, _ = roc_curve(y, p)
        precision, recall, _ = precision_recall_curve(y, p)
        observed, estimated = calibration_curve(y, p, n_bins=10, strategy="quantile")
        for kind, x, value in (("ROC", fpr, tpr), ("PR", recall, precision),
                               ("Reliability", estimated, observed)):
            curves.extend(dict(model=name, curve=kind, x=a, y=b) for a, b in zip(x, value))
    pd.DataFrame(curves).to_csv(reports / "test_curves.csv", index=False)

    p = probabilities[winner]
    threshold = locked[winner]["threshold"]
    wrong = np.flatnonzero((p >= threshold) != y)
    errors = []
    for label in (0, 1):
        choices = sorted((i for i in wrong if y[i] == label),
                         key=lambda i: abs(p[i] - threshold), reverse=True)
        for i in choices[:8]:
            row = rows[i]
            errors.append(dict(case="FN" if label else "FP", source=row["source"],
                               sample_id=hashlib.sha256(row["row_id"].encode()).hexdigest()[:16],
                               score=p[i], threshold=threshold, url_chars=len(row["url"]),
                               text_chars=row.get("text_chars", len(row.get("text") or "")),
                               text_truncated=bool(row.get("text_truncated")),
                               has_dom=bool(row.get("dom_available"))))
    pd.DataFrame(errors, columns=["case", "source", "sample_id", "score", "threshold",
                                  "url_chars", "text_chars", "text_truncated", "has_dom"]).to_csv(
        reports / "test_error_examples.csv", index=False)
