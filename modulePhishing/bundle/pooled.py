"""Matched three-source comparisons and leave-one-source-out evaluation."""
from copy import copy
import gzip
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_curve

from classical import Classical
from common import (apply_calibration, atomic_json, calibration_partition,
                    fit_preprocess, fpr_threshold, metrics, numeric_matrix, platt_fit, sha, verified_path)
from report_diagnostics import threshold_counts, write_diagnostics
from stacking_final import (BRANCHES, SOURCES, branch_scores, fit_branch,
                            grouped_folds, require_classes, weights)


class Stacking:
    kind = "stacking_oof"

    def fit(self, rows, seed):
        oof = np.full((len(rows), len(BRANCHES)), np.nan)
        for fit, held in grouped_folds(rows, seed):
            inner = [rows[i] for i in fit]
            require_classes(inner, "stacking inner train")
            branches = {b: fit_branch(inner, b, seed) for b in BRANCHES}
            oof[held] = branch_scores(branches, [rows[i] for i in held])
        if not np.isfinite(oof).all():
            raise ValueError("Incomplete OOF scores")
        self.meta = LogisticRegression(random_state=seed).fit(
            oof, [row["y"] for row in rows], sample_weight=weights(rows))
        self.branches = {b: fit_branch(rows, b, seed) for b in BRANCHES}
        return self

    def logits(self, rows):
        return self.meta.decision_function(branch_scores(self.branches, rows))


def labels(rows):
    return np.asarray([row["y"] for row in rows])


def operating_tpr(y, score, cap):
    fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
    return float(tpr[fpr <= cap].max())


def lock_threshold(raw, rows, cap):
    y = labels(rows)
    fit = calibration_partition(rows)
    if set(y[fit]) != {0, 1} or set(y[~fit]) != {0, 1}:
        raise ValueError("Both labels needed in the two calibration partitions")
    calibrator = platt_fit(raw[fit], y[fit])
    probabilities = apply_calibration(raw[~fit], calibrator)
    return dict(calibrator=calibrator, threshold=fpr_threshold(y[~fit], probabilities, cap))


def evaluate(name, rows, raw, locked, cap):
    sources = np.asarray([row["source"] for row in rows])
    y = labels(rows)
    probabilities = apply_calibration(raw, locked["calibrator"])
    for source in (*sorted(set(sources)), "pooled"):
        mask = np.ones(len(rows), dtype=bool) if source == "pooled" else sources == source
        yield dict(model=name, source=source, n=int(mask.sum()), positives=int(y[mask].sum()),
                   tpr_at_fpr_1=operating_tpr(y[mask], probabilities[mask], cap),
                   **metrics(y[mask], probabilities[mask], locked["threshold"]))


def attach_graphs(parts, root, ready, manifest, mapping, archive, vn, config, settings, benchmark_keys):
    from final_cohorts import comp_input_sha, compphish_rows, source_labeled_vn
    from collections import Counter
    from dom_graph import build_graph

    for key, path in (("mapping", mapping), ("archive", archive), ("vn", vn)):
        if comp_input_sha(path) != manifest["input_hashes"][key]:
            raise ValueError(f"Input checksum mismatch: {key}")
    wanted = {(r["source"], r["row_id"]): r for rows in parts.values() for r in rows}

    benchmark_pages = {}

    def attach(source, key, raw):
        row = wanted.get((source, key))
        if row is None:
            return
        html = raw.get("html")
        if (isinstance(html, str) and raw["url"].strip() == row["url"].strip()
                and hashlib.sha256(html.encode()).hexdigest() == row["html_hash"]):
            row["_graph"] = build_graph(row["url"], html, settings)
            if (source, key) in benchmark_keys:
                benchmark_pages[source, key] = (row["url"], html)
            del wanted[(source, key)]

    def consume_phresh(stream):
        for line in stream:
            raw = json.loads(line)
            attach("phreshphish", raw["row_id"], raw)

    for split in ("train", "validation", "calibration"):
        path = verified_path(root, f"development/{split}_raw_html.jsonl.gz", ready)
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            consume_phresh(stream)
    with zipfile.ZipFile(verified_path(root, "holdout_sealed.zip", ready)) as zf:
        with zf.open("holdout_raw_html.jsonl.gz") as file, gzip.GzipFile(fileobj=file) as gz:
            consume_phresh(io.TextIOWrapper(gz, encoding="utf-8"))
    comp = dict(mapping=mapping, html_zip=archive if archive.is_file() else None, root=archive)
    for source, stream in (("compphish", compphish_rows(comp, config["max_html_chars"])),
                           ("phishvn", source_labeled_vn(vn, Counter()))):
        for raw in stream:
            attach(source, source + ":" + str(raw["source_id"]), raw)
    if wanted:
        raise ValueError(f"Missing verified raw HTML for {len(wanted)} cohort rows")
    return [benchmark_pages[key] for key in benchmark_keys]


def prepare_models(parts, preprocess, settings, config, manifest, root, ready,
                   mapping, archive, vn, bundle, output):
    import torch
    from huggingface_hub import snapshot_download
    from inference import arrays_from_rows, predict_spec
    from models import transformers_api
    from train_engine import fit_one

    cap = settings["target_fpr"]
    seed = settings["selection_seed"]
    specs, locked, validation, results = {}, {}, [], []
    scores = {}
    validation_scores = {}
    training, dev = parts["train"], parts["validation"]

    snapshot = snapshot_download(settings["model_id"], revision=settings["model_revision"],
                                 allow_patterns=["config.json", "model.safetensors",
                                                 "tokenizer*", "vocab.txt", "special_tokens_map.json"])
    tokenizer = transformers_api()[2].from_pretrained(snapshot, local_files_only=True)

    def register(name, kind, path, raw):
        specs[name] = dict(kind=kind, path=path)
        y = labels(dev)
        validation_logits = raw("validation")
        validation_scores[name] = validation_logits
        validation.append(dict(model=name, ap=average_precision_score(y, validation_logits),
                               tpr_at_fpr_1=operating_tpr(y, validation_logits, cap)))
        scores[name] = raw

    for name in ("tfidf_url", "tfidf_text", "lightgbm_numeric", "stacking_oof", "tfidf_full"):
        print("Train:", name, flush=True)
        if name == "tfidf_full":
            base_tfidf = Classical(name, preprocess, settings)
            tfidf_matrix = base_tfidf.matrix(training, fit=True)
            model = base_tfidf.fit_matrix(tfidf_matrix, training, dev)
        elif name == "stacking_oof":
            model = Stacking().fit(training, seed)
        else:
            model = Classical(name, preprocess, settings).fit(training, dev)
        path = f"models/{name}.joblib"
        joblib.dump(model, bundle / path)
        if name == "lightgbm_numeric":
            importance = model.estimator.booster_.feature_importance(importance_type="gain")
            pd.DataFrame(dict(feature=preprocess["keys"], gain=importance)).sort_values(
                "gain", ascending=False).to_csv(bundle / "reports" / "lightgbm_gain.csv", index=False)
        register(name, "classical", path,
                 lambda split, fitted=model: np.concatenate([
                     fitted.logits(parts[split][i:i + 512])
                     for i in range(0, len(parts[split]), 512)]))

    for weight in (3, 6):
        name = f"tfidf_full_vn_{weight}x"
        weights = [weight if r["source"] == "phishvn" and r["y"] else 1 for r in training]
        model = copy(base_tfidf).fit_matrix(tfidf_matrix, training, dev, sample_weight=weights)
        path = f"models/{name}.joblib"
        joblib.dump(model, bundle / path)
        register(name, "classical", path, lambda split, fitted=model: np.concatenate([
            fitted.logits(parts[split][i:i + 512]) for i in range(0, len(parts[split]), 512)]))

    del tfidf_matrix
    rng = np.random.default_rng(seed)
    benchmark_keys = []
    for source in SOURCES:
        ids = sorted(r["row_id"] for r in dev if r["source"] == source)
        benchmark_keys.extend((source, key) for key in rng.choice(ids, min(len(ids), 12), replace=False))
    benchmark_pages = attach_graphs(parts, root, ready, manifest, mapping, archive, vn,
                                    config, settings, benchmark_keys)
    tokenizer.model_max_length = 10**9
    tokenizer.save_pretrained(bundle / "tokenizer")
    arrays = {}
    for split, rows in parts.items():
        arrays[split] = arrays_from_rows(rows, tokenizer, preprocess, settings)
        for row in rows:
            del row["_graph"]
    variants = ("url", "text", "dom_stats", "dom", "url_text", "url_dom", "text_dom",
                "concat", "gated", "cross_attention_stats", "cross_attention")
    code = Path(__file__).parent
    contract = dict(cohort_sha256=manifest["sha256"], settings=settings,
                    code={p.name: sha(p) for p in sorted(code.glob("*.py"))})
    for name in variants:
        directory = output / "checkpoints" / name
        fit_one(settings, name, seed, arrays["train"], arrays["validation"],
                snapshot, directory, dict(contract, variant=name))
        path = f"models/{name}.pt"
        (bundle / path).symlink_to((directory / "best.pt").resolve())
        spec = dict(kind="neural", path=path)
        register(name, "neural", path,
                 lambda split, specification=spec: predict_spec(
                     specification, bundle, parts[split], arrays[split],
                     torch.device("cuda:0"), settings["batch_size"]))
    eligible = {"tfidf_full", "stacking_oof", "concat", "gated",
                "cross_attention_stats", "cross_attention"}
    ranking = sorted(validation, key=lambda r: (-r["tpr_at_fpr_1"], -r["ap"], r["model"]))
    winner = next(row["model"] for row in ranking if row["model"] in eligible)
    for row in ranking:
        row["eligible"] = row["model"] in eligible
        row["selected"] = row["model"] == winner
    reports = bundle / "reports"
    pd.DataFrame(ranking).to_csv(reports / "validation_metrics.csv", index=False)
    atomic_json(reports / "validation_selection.json", dict(winner=winner, ranking=ranking))
    vn_validation = np.array([r["source"] == "phishvn" for r in dev])
    vn_labels = labels(dev)[vn_validation]
    vn_ranking = []
    for name in ("tfidf_full", "tfidf_full_vn_3x", "tfidf_full_vn_6x",
                 "cross_attention_stats", "stacking_oof"):
        logits = validation_scores[name][vn_validation]
        vn_ranking.append(dict(model=name, positives=int(vn_labels.sum()),
                               tpr_at_fpr_1=operating_tpr(vn_labels, logits, cap),
                               ap=average_precision_score(vn_labels, logits)))
    vn_ranking.sort(key=lambda row: (-row["tpr_at_fpr_1"], -row["ap"], row["model"]))
    vn_pick = vn_ranking[0]["model"]
    pd.DataFrame(vn_ranking).to_csv(reports / "phishvn_validation.csv", index=False)
    calibration_scores = {}
    for name, raw in scores.items():
        calibration_scores[name] = raw("calibration")
        locked[name] = lock_threshold(calibration_scores[name], parts["calibration"], cap)
    cal_vn = np.array([r["source"] == "phishvn" for r in parts["calibration"]])
    local_locks = {}
    for name in dict.fromkeys(("cross_attention_stats", vn_pick)):
        cal_scores = apply_calibration(calibration_scores[name][cal_vn], locked[name]["calibrator"])
        local_locks[name] = dict(locked[name], threshold=fpr_threshold(
            labels(parts["calibration"])[cal_vn], cal_scores, cap))
    atomic_json(reports / "thresholds_before_test.json",
                dict(pooled=locked, phishvn_priority=local_locks, phishvn_pick=vn_pick,
                     local_benign=int((labels(parts["calibration"])[cal_vn] == 0).sum())))
    threshold_counts(parts["calibration"], cap).to_csv(reports / "threshold_counts.csv", index=False)
    probabilities = {}
    vn_results = []
    for name, raw in scores.items():
        logits = raw("test")
        results.extend(evaluate(name, parts["test"], logits, locked[name], cap))
        probabilities[name] = apply_calibration(logits, locked[name]["calibrator"])
        if name in local_locks:
            vn_results.extend(dict(row, policy=policy) for policy, lock in (
                ("pooled", locked[name]), ("phishvn_priority", local_locks[name]))
                for row in evaluate(name, parts["test"], logits, lock, cap))
    pd.DataFrame(vn_results).to_csv(reports / "phishvn_policies.csv", index=False)
    agreement = []
    for label in (0, 1):
        for source in (*SOURCES, "pooled"):
            mask = np.array([r["y"] == label and (source == "pooled" or r["source"] == source)
                             for r in parts["test"]])
            a, b = (probabilities[name][mask] >= locked[name]["threshold"]
                    for name in ("tfidf_full", "cross_attention_stats"))
            agreement.append(dict(source=source, label=label, both=int((a & b).sum()),
                                  tfidf_only=int((a & ~b).sum()), cross_only=int((~a & b).sum()),
                                  neither=int((~a & ~b).sum())))
    pd.DataFrame(agreement).to_csv(reports / "paired_alerts.csv", index=False)
    write_diagnostics(parts["test"], probabilities, locked, winner, sorted(eligible),
                      reports, cap, settings["bootstrap_repeats"], seed)
    comparator = next(row["model"] for row in ranking
                      if row["model"] in eligible - {"stacking_oof"})
    run_loso(parts, settings, reports, comparator, arrays, snapshot, output, contract)
    keep = {winner, "tfidf_url", "cross_attention", "cross_attention_stats", "tfidf_full", vn_pick}
    for name, spec in specs.items():
        file = bundle / spec["path"]
        if name not in keep:
            file.unlink()
        elif file.is_symlink():
            checkpoint = file.resolve(strict=True)
            file.unlink()
            shutil.copyfile(checkpoint, file)
    return winner, {name: specs[name] for name in sorted(keep)}, locked, results, vn_pick, benchmark_pages


def run_loso(parts, settings, reports, comparator, arrays, snapshot, output, contract):
    import torch
    from inference import predict_spec
    from train_engine import fit_one

    records = []
    cap, seed = settings["target_fpr"], settings["selection_seed"]
    for held in SOURCES:
        indexes = {
            split: np.flatnonzero([row["source"] == held if split == "test"
                                  else row["source"] != held for row in rows])
            for split, rows in parts.items()
        }
        subset = {split: [parts[split][i] for i in ids] for split, ids in indexes.items()}
        training, dev = subset["train"], subset["validation"]
        calibration, test = subset["calibration"], subset["test"]
        stacking = Stacking().fit(training, seed)
        preprocess = fit_preprocess(training)
        if comparator == "tfidf_full":
            model = Classical(comparator, preprocess, settings).fit(training, dev)
            baseline_cal, baseline_test = model.logits(calibration), model.logits(test)
        else:
            fold_arrays = {}
            for split, ids in indexes.items():
                fold_arrays[split] = {key: values[ids] for key, values in arrays[split].items()
                                      if key != "dom"}
                fold_arrays[split]["dom"] = (
                    numeric_matrix(subset[split], preprocess)[:, preprocess["dom_indices"]])
            directory = output / "checkpoints" / "loso" / held / comparator
            fit_one(settings, comparator, seed, fold_arrays["train"], fold_arrays["validation"],
                    snapshot, directory, dict(contract, held_source=held, variant=comparator))
            spec = dict(kind="neural", path="best.pt")
            device = torch.device("cuda:0")
            baseline_cal, baseline_test = [
                predict_spec(spec, directory, subset[split], fold_arrays[split],
                             device, settings["batch_size"])
                for split in ("calibration", "test")
            ]
        for name, cal_raw, test_raw in (
            (comparator, baseline_cal, baseline_test),
            ("stacking_oof", stacking.logits(calibration), stacking.logits(test)),
        ):
            locked = lock_threshold(cal_raw, calibration, cap)
            records.append(next(evaluate(name, test, test_raw, locked, cap)))
    atomic_json(reports / "loso_protocol.json", dict(
        comparator=comparator, comparator_selection="pooled validation; exploratory LOSO",
        held_sources=list(SOURCES), seed=seed))
    pd.DataFrame(records).to_csv(reports / "loso_metrics.csv", index=False)
