"""Offline page inference. Never fetches or executes supplied URLs/HTML."""

from pathlib import Path
import json
import time
import joblib
import numpy as np
import torch
from common import (
    sha,
    numeric_values,
    view_text,
    apply_calibration,
    sigmoid,
    availability,
)
from dom_graph import build_graph, GRAPH_KEYS
from inference import arrays_from_rows
from models import transformers_api, load_detector, forward_batch



class PhishingRuntime:
    def __init__(self, directory, device=None, classifier=None):
        self.root = Path(directory).resolve()
        manifest = json.loads((self.root / "manifest.json").read_text())
        for name, expected in manifest["files"].items():
            path = (self.root / name).resolve()
            if not path.is_relative_to(self.root) or sha(path) != expected:
                raise ValueError("Bundle integrity mismatch: " + name)
        self.metadata = json.loads((self.root / "runtime.json").read_text())
        if classifier is not None:
            options = self.metadata.get("classifier_options", {})
            if classifier not in options:
                raise ValueError(f"Unknown classifier profile: {classifier}")
            self.metadata["winner"] = options[classifier]
            self.metadata["winner_calibration"] = self.metadata["models"][classifier]
            self.metadata["winner_name"] = classifier
        self.settings = self.metadata["settings"]
        self.preprocess = json.loads((self.root / "preprocess.json").read_text())
        self.device = torch.device(
            device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        self.loaded = {}
        self.tokenizer = None
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "exported_dataset_parser", self.root / "dataset_extract.py"
        )
        self.parser = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.parser)

    def _tokenizer(self):
        if self.tokenizer is None:
            _, _, AutoTokenizer = transformers_api()
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.root / "tokenizer"), local_files_only=True
            )
            self.tokenizer.model_max_length = 10**9
        return self.tokenizer

    def _load(self, spec):
        key = spec["path"]
        if key not in self.loaded:
            if spec["kind"] == "classical":
                self.loaded[key] = joblib.load(self.root / key)
            else:
                self.loaded[key] = load_detector(self.root / key, self.device)[0]
        return self.loaded[key]

    def _raw(self, records, spec, arrays=None):
        if spec["kind"] == "classical":
            return np.asarray(self._load(spec).logits(records), dtype=float)
        if arrays is None:
            arrays = arrays_from_rows(
                records, self._tokenizer(), self.preprocess, self.settings
            )
        if spec["kind"] == "late":
            p = np.stack(
                [
                    sigmoid(self._raw(records, part, arrays))
                    for part in spec["components"]
                ],
                -1,
            )
            mask = arrays["availability"]
            mean = (p * mask).sum(-1) / mask.sum(-1).clip(1)
            mean = mean.clip(1e-7, 1 - 1e-7)
            return np.log(mean / (1 - mean))
        model = self._load(spec)
        model.eval()
        batch = {k: torch.as_tensor(v, device=self.device) for k, v in arrays.items()}
        with torch.inference_mode():
            return forward_batch(model, batch)["logits"].float().cpu().numpy()

    def predict_records(self, records, fallback=False):
        name = "fallback" if fallback else "winner"
        spec = self.metadata[name]
        logits = self._raw(records, spec)
        return apply_calibration(
            logits, self.metadata[name + "_calibration"]["calibrator"]
        )

    def _record(self, url, html):
        self.parser.parse_url(url)
        if html is None or not str(html).strip():
            return (
                dict(
                    url=str(url),
                    text="",
                    priority_text="",
                    numeric={},
                    url_numeric=self.parser.url_features(url),
                    dom_available=False,
                ),
                True,
                "missing_html",
            )
        try:
            record = self.parser.extract_expanded(
                url, str(html), self.metadata["data_config"]
            )
            record["_graph"] = build_graph(url, html, self.settings)
            return record, False, "html_available"
        except ValueError as error:
            if "HTML" not in str(error):
                raise
            return (
                dict(
                    url=str(url),
                    text="",
                    priority_text="",
                    numeric={},
                    url_numeric=self.parser.url_features(url),
                    dom_available=False,
                ),
                True,
                "html_unusable",
            )

    def analyze(self, url, html=None, include_embedding=False):
        record, fallback, status = self._record(url, html)
        name = "fallback" if fallback else "winner"
        p = float(self.predict_records([record], fallback)[0])
        threshold = self.metadata[name + "_calibration"]["threshold"]
        answer = dict(
            phishing_probability=p,
            threshold=threshold,
            prediction="phishing" if p >= threshold else "benign",
            route="url_fallback" if fallback else self.metadata["winner_name"],
            html_status=status,
            modality_availability=availability([record])[0].tolist(),
            dom_graph_truncated=bool(
                record.get("_graph", {}).get("graph_truncated", False)
            ),
            probability_scope="calibrated to curated source cohort; not deployment phishing prevalence",
            dataset_id=self.metadata["dataset_id"],
        )
        if include_embedding:
            spec = self.metadata["representation"]
            arrays = arrays_from_rows(
                [record], self._tokenizer(), self.preprocess, self.settings
            )
            model = self._load(spec)
            batch = {
                k: torch.as_tensor(v, device=self.device) for k, v in arrays.items()
            }
            with torch.inference_mode():
                answer["embedding"] = (
                    forward_batch(model, batch)["embedding"]
                    .float()
                    .cpu()
                    .numpy()[0]
                    .tolist()
                )
            answer["embedding_model"] = self.metadata["representation_name"]
            answer["embedding_sha256"] = self.metadata["embedding_sha256"]
            answer["embedding_scope"] = (
                "separate learned phishing representation; may differ from selected classifier"
            )
        return answer

    def explain(self, url, html, steps=16):
        record, fallback, _ = self._record(url, html)
        spec = self.metadata["fallback" if fallback else "winner"]
        if spec["kind"] == "classical":
            return self._load(spec).contributions([record])
        if spec["kind"] == "late":
            original = float(self.predict_records([record])[0])
            without = dict(record, text="", priority_text="")
            return dict(
                method="conditional text-removal sensitivity",
                original_probability=original,
                without_text_probability=float(self.predict_records([without])[0]),
                scope="Feature intervention, not proof of a malicious phrase",
            )
        model = self._load(spec)
        if model.text_encoder is None:
            return dict(
                method="text attribution unavailable",
                reason="Selected model has no text branch",
            )
        if steps < 2 or steps > 128:
            raise ValueError("Use 2–128 integration steps")
        tokenizer = self._tokenizer()
        arrays = arrays_from_rows([record], tokenizer, self.preprocess, self.settings)
        batch = {k: torch.as_tensor(v, device=self.device) for k, v in arrays.items()}
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        layer = model.text_encoder.get_input_embeddings()
        ids = batch["input_ids"].long()
        actual = layer(ids).detach()
        base_ids = torch.full_like(ids, tokenizer.pad_token_id)
        special = (
            torch.tensor(
                tokenizer.get_special_tokens_mask(
                    ids[0].tolist(), already_has_special_tokens=True
                ),
                device=self.device,
            )
            .bool()
            .unsqueeze(0)
        )
        base_ids = torch.where(special, ids, base_ids)
        baseline = layer(base_ids).detach()
        delta = actual - baseline
        total = torch.zeros_like(actual)
        endpoints = []
        for i in range(steps + 1):
            value = (baseline + (i / steps) * delta).detach().requires_grad_(True)
            arguments = {
                k: batch[k]
                for k in [
                    "url",
                    "input_ids",
                    "attention_mask",
                    "dom",
                    "availability",
                    *GRAPH_KEYS,
                ]
            }
            with torch.enable_grad():
                logit = model(**arguments, inputs_embeds=value)["logits"].sum()
                gradient = torch.autograd.grad(logit, value)[0]
            total += gradient * (0.5 if i in (0, steps) else 1.0)
            if i in (0, steps):
                endpoints.append(float(logit.detach()))
        attribution = (delta * total / steps).sum(-1)[0].detach().cpu().numpy()
        tokens = tokenizer.convert_ids_to_tokens(ids[0].tolist())
        active = batch["attention_mask"][0].cpu().numpy().astype(bool)
        content = np.flatnonzero(active & ~special[0].cpu().numpy())
        deletion = dict(
            scope="fixed-length PAD embedding intervention; model sensitivity, not ground-truth localization"
        )
        if len(content):
            k = max(1, int(np.ceil(0.1 * len(content))))
            top = content[np.argsort(attribution[content])[::-1][:k]]
            rng = np.random.default_rng(2026)
            effects = []
            with torch.inference_mode():
                for indices in [top] + [
                    rng.choice(content, k, replace=False) for _ in range(5)
                ]:
                    altered = actual.clone()
                    altered[:, indices] = baseline[:, indices]
                    value = float(
                        model(**arguments, inputs_embeds=altered)["logits"][0]
                    )
                    effects.append(endpoints[-1] - value)
                kept = baseline.clone()
                kept[:, top] = actual[:, top]
                kept_logit = float(model(**arguments, inputs_embeds=kept)["logits"][0])
            deletion.update(
                k=k,
                comprehensiveness_logit_drop=effects[0],
                sufficiency_logit_drop=endpoints[-1] - kept_logit,
                top_signed_ig_logit_drop=effects[0],
                random_logit_drop_mean=float(np.mean(effects[1:])),
                random_repeats=5,
            )
        return dict(
            method="Integrated Gradients on raw phishing logit",
            steps=steps,
            deletion_diagnostic=deletion,
            baseline="PAD embeddings at content positions; original special tokens and attention mask",
            completeness_residual=float(
                sum(endpoints[-1:]) - sum(endpoints[:1]) - attribution.sum()
            ),
            tokens=[
                dict(token=t, attribution=float(a))
                for t, a, keep in zip(tokens, attribution, active)
                if keep
            ],
            scope="Attribution to the selected neural text branch, not forensic evidence",
        )
