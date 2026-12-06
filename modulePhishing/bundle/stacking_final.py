import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler

SOURCES = ("phreshphish", "compphish", "phishvn")
BRANCHES = ("url", "text", "dom")


def x(row, branch):
    if branch == "text":
        return (row.get("priority_text") or row.get("text") or "")[:2000]
    features = row["url_numeric"] if branch == "url" else row["numeric"]
    excluded = {"lang", "language", "text_length", "text_chars", "has_text"}
    return {k: v for k, v in features.items()
            if k not in excluded and isinstance(v, (int, float)) and np.isfinite(v)}


def fit_branch(rows, branch, seed):
    transform = (TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2,
                                  max_features=40000, sublinear_tf=True)
                 if branch == "text" else DictVectorizer())
    model = make_pipeline(transform, MaxAbsScaler(), LogisticRegression(
        C=1.0, max_iter=1000, random_state=seed))
    model.fit([x(r, branch) for r in rows], [r["y"] for r in rows],
              logisticregression__sample_weight=weights(rows))
    return model


def branch_scores(models, rows):
    return np.column_stack([models[b].decision_function([x(r, b) for r in rows])
                            for b in BRANCHES])


def groups(rows):
    return np.array([r["group"] if r["source"] == "phreshphish" else r["domain_group"]
                     for r in rows])


def grouped_folds(rows, seed):
    y = np.array([r["y"] for r in rows])
    return StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(y, y, groups(rows))


def require_classes(rows, context):
    if {r["y"] for r in rows} != {0, 1}:
        raise ValueError("Both labels required: " + context)


def weights(rows):
    counts = pd.Series([(r["source"], r["y"]) for r in rows]).value_counts()
    w = np.array([1 / counts[(r["source"], r["y"])] for r in rows])
    return w / w.mean()
