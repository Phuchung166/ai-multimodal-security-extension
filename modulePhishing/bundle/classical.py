"""Strong, independently fitted classical baselines."""

from pathlib import Path
import joblib
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier, early_stopping
from common import view_text, numeric_matrix


class Classical:
    def __init__(self, kind, preprocess, settings):
        self.kind, self.preprocess, self.settings = kind, preprocess, settings
        self.url_vectorizer = None
        self.word_vectorizer = None
        self.char_vectorizer = None

    def matrix(self, rows, fit=False):
        if self.kind == "lightgbm_numeric":
            return numeric_matrix(rows, self.preprocess)
        parts = []
        if self.kind in ("tfidf_url", "tfidf_full"):
            if fit:
                self.url_vectorizer = TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(2, 5),
                    max_features=self.settings["tfidf_url_features"],
                    min_df=2,
                    sublinear_tf=True,
                    dtype=np.float32,
                )
            method = (
                self.url_vectorizer.fit_transform
                if fit
                else self.url_vectorizer.transform
            )
            parts.append(method([str(r["url"]) for r in rows]))
        if self.kind in ("tfidf_text", "tfidf_full"):
            texts = [view_text(r) for r in rows]
            if fit:
                self.word_vectorizer = TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=self.settings["tfidf_text_features"],
                    min_df=2,
                    sublinear_tf=True,
                    dtype=np.float32,
                )
                self.char_vectorizer = TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    max_features=self.settings["tfidf_text_features"],
                    min_df=2,
                    sublinear_tf=True,
                    dtype=np.float32,
                )
            for vectorizer in (self.word_vectorizer, self.char_vectorizer):
                parts.append(
                    (vectorizer.fit_transform if fit else vectorizer.transform)(texts)
                )
        if self.kind == "tfidf_full":
            parts.append(csr_matrix(numeric_matrix(rows, self.preprocess) * 0.25))
        return hstack(parts, format="csr")

    def fit(self, training, validation, sample_weight=None):
        x = self.matrix(training, True)
        return self.fit_matrix(x, training, validation, sample_weight)

    def fit_matrix(self, x, training, validation, sample_weight=None):
        y = np.asarray([r["y"] for r in training])
        if self.kind == "lightgbm_numeric":
            v = self.matrix(validation)
            self.estimator = LGBMClassifier(
                n_estimators=1500,
                learning_rate=0.03,
                num_leaves=31,
                min_child_samples=40,
                colsample_bytree=0.9,
                reg_lambda=2.0,
                n_jobs=4,
                random_state=42,
                verbosity=-1,
                deterministic=True,
                force_col_wise=True,
                metric="average_precision",
            )
            self.estimator.fit(
                x,
                y,
                eval_set=[(v, [r["y"] for r in validation])],
                eval_metric="average_precision",
                callbacks=[early_stopping(80, first_metric_only=True, verbose=False)],
            )
        else:
            self.estimator = LogisticRegression(
                C=1.0 if self.kind == "tfidf_url" else 4.0,
                solver="liblinear",
                max_iter=1500,
                random_state=42,
            )
            self.estimator.fit(x, y, sample_weight=sample_weight)
        return self

    def logits(self, rows):
        x = self.matrix(rows)
        if self.kind == "lightgbm_numeric":
            return self.estimator.booster_.predict(x, raw_score=True)
        return self.estimator.decision_function(x)

    def contributions(self, rows, top=12):
        x = self.matrix(rows)
        if self.kind == "lightgbm_numeric":
            values = self.estimator.booster_.predict(x, pred_contrib=True)[0]
            names = self.preprocess["keys"]
            bias = float(values[-1])
            values = values[:-1]
        else:
            names = []
            for label, vectorizer in [
                ("url", self.url_vectorizer),
                ("word", self.word_vectorizer),
                ("char", self.char_vectorizer),
            ]:
                if vectorizer is not None:
                    names.extend(
                        label + ":" + n for n in vectorizer.get_feature_names_out()
                    )
            if self.kind == "tfidf_full":
                names.extend(self.preprocess["keys"])
            values = np.asarray(x.multiply(self.estimator.coef_).toarray()[0])
            bias = float(self.estimator.intercept_[0])
        indices = np.argsort(np.abs(values))[::-1][:top]
        return dict(
            method=(
                "TreeSHAP raw-logit contributions"
                if self.kind == "lightgbm_numeric"
                else "exact linear raw-logit contributions"
            ),
            bias=bias,
            total_logit=float(bias + values.sum()),
            features=[
                dict(feature=str(names[i]), contribution=float(values[i]))
                for i in indices
            ],
        )
