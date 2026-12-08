import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_curve
from threadpoolctl import threadpool_limits

from common import SEED, atomic_path, write_json
from models import Encoder, design, fit_classifier


LOCAL_METHODS = ("tfidf", "features", "embedding", "confounds")


def sample_weights(frame, positive_share=0.5):
    group_sizes = frame.groupby(["group_id", "label"])["id"].transform("size")
    weights = 1.0 / group_sizes.to_numpy()
    y = frame.label.to_numpy()
    weights[y == 0] *= (1 - positive_share) / weights[y == 0].sum()
    weights[y == 1] *= positive_share / weights[y == 1].sum()
    return weights / weights.mean()


def threshold_for(labels, scores, weights=None):
    precision, recall, cutoffs = precision_recall_curve(labels, scores, sample_weight=weights)
    denominator = np.maximum(precision + recall, 1e-12)
    f_score = (2 * precision * recall / denominator)[:-1]
    return float(cutoffs[np.flatnonzero(f_score >= f_score.max() - 1e-12)[-1]])


def summaries(labels, scores, threshold, weights=None):
    fpr, tpr, _ = roc_curve(labels, scores, sample_weight=weights)
    return {
        "ap": float(average_precision_score(labels, scores, sample_weight=weights)),
        "tpr_at_fpr_1pct": float(tpr[fpr <= 0.01].max()),
        "f1": float(f1_score(labels, scores >= threshold, sample_weight=weights)),
        "threshold": float(threshold),
    }


def fit(corpus, encoder_folder, threads, methods):
    train = corpus[corpus.split == "train"].reset_index(drop=True)
    val = corpus[corpus.split == "val"].reset_index(drop=True)
    train_weights = sample_weights(train)
    val_weights = sample_weights(val, positive_share=0.24)
    bundle = {"version": 1, "models": {}, "thresholds": {}, "ensemble_methods": []}
    scores = {}
    report = {}
    with threadpool_limits(limits=threads):
        for method in methods:
            print(f"Training {method} on {len(train)} documents", flush=True)
            if method == "embedding":
                encoder = Encoder(encoder_folder, threads)
                x_train = encoder.transform(train.text.tolist())
                x_val = encoder.transform(val.text.tolist())
            else:
                x_train = design(train.text.tolist(), method)
                x_val = design(val.text.tolist(), method)
            model = fit_classifier(method, x_train, train.label.to_numpy(), train_weights)
            bundle["models"][method] = model
            scores[method] = model.decision_function(x_val)
            print(f"Validation {method} AP {average_precision_score(val.label, scores[method]):.4f}", flush=True)
        members = [method for method in methods if method != "confounds"]
        blend = LogisticRegression(C=0.2, random_state=SEED, max_iter=600)
        matrix = np.column_stack([scores[method] for method in members])
        blend.fit(matrix, val.label.to_numpy(), sample_weight=val_weights)
        bundle["models"]["ensemble"] = blend
        bundle["ensemble_methods"] = members
        scores["ensemble"] = blend.decision_function(matrix)
    for method, values in scores.items():
        cutoff = threshold_for(val.label.to_numpy(), values, val_weights)
        bundle["thresholds"][method] = cutoff
        report[method] = summaries(val.label.to_numpy(), values, cutoff, val_weights)
    bundle["selected"] = max([*members, "ensemble"], key=lambda method: report[method]["ap"])
    return bundle, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="data/corpus.parquet")
    parser.add_argument("--encoder", default="artifacts/encoder")
    parser.add_argument("--model", type=Path, default=Path("artifacts/detector.joblib"))
    parser.add_argument("--report", type=Path, default=Path("results/validation.json"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    bundle, report = fit(pd.read_parquet(args.corpus), args.encoder, args.threads, LOCAL_METHODS)
    with atomic_path(args.model) as temp:
        joblib.dump(bundle, temp, compress=3)
    write_json(args.report, {"selection": bundle["selected"], "methods": report})
    print("Selected", bundle["selected"], flush=True)


if __name__ == "__main__":
    main()
