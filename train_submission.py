import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from tldextract import TLDExtract

from common import SEED, atomic_path, registrable_domain, stable_id, write_json
from experiments import csv_output, metrics, official
from models import design, fit_classifier
from train import sample_weights, threshold_for


METHODS = ("tfidf", "web")


def domains(frame):
    psl = TLDExtract(cache_dir=None, suffix_list_urls=(), include_psl_private_domains=True)
    def group(row):
        return registrable_domain(psl, row.url) or stable_id("doc", row.id)
    return np.asarray([group(row) for row in frame.itertuples()])


def fold_ids(labels, groups, folds, seed):
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    return splitter.split(np.empty(len(labels)), labels, groups)


def fit_components(public, external, paired_frame, labels, indices, paired_weight):
    public_weight = np.full(len(indices), 1.0 - paired_weight)
    pair_weight = sample_weights(paired_frame, positive_share=0.24)
    pair_weight *= paired_weight * len(indices) / len(pair_weight)
    target = np.concatenate((labels[indices], paired_frame.label.to_numpy()))
    weights = np.concatenate((public_weight, pair_weight))
    models = {}
    for method in METHODS:
        parts = (public[method], external[method])
        data = (
            [parts[0][i] for i in indices] + parts[1]
            if method == "tfidf"
            else np.concatenate((parts[0][indices], parts[1]))
        )
        models[method] = fit_classifier(method, data, target, weights)
    return models


def base_scores(models, values, indices):
    return np.column_stack([
        models[method].decision_function(
            [values[method][i] for i in indices] if method == "tfidf" else values[method][indices]
        )
        for method in METHODS
    ])


def calibrator(scores, labels, seed):
    blend = LogisticRegression(C=0.3, random_state=seed, max_iter=800)
    blend.fit(scores, labels)
    return blend


def ensemble_bundle(models, blend, thresholds):
    return {
        "version": 1, "selected": "ensemble", "models": {**models, "ensemble": blend},
        "ensemble_methods": list(METHODS), "thresholds": thresholds,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", type=Path, default=Path("public.parquet"))
    parser.add_argument("--corpus", default="data/corpus.parquet")
    parser.add_argument("--output", type=Path, default=Path("artifacts/submission.joblib"))
    parser.add_argument("--results", type=Path, default=Path("results/submission"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--paired-weight", type=float, default=0.20)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if not 0 < args.paired_weight < 1 or args.folds < 3 or args.threads < 1:
        parser.error("expected positive threads, folds >= 3, and 0 < paired weight < 1")
    args.results.mkdir(parents=True, exist_ok=True)
    public_frame = pd.read_parquet(args.public)
    pair_frame = pd.read_parquet(args.corpus)
    pair_frame = pair_frame[pair_frame.split == "train"]
    groups = domains(public_frame)
    target = public_frame.label.to_numpy()
    n = len(target)
    all_indices = np.arange(n)
    oof_base = np.full((n, len(METHODS)), np.nan)
    oof_base_pred = np.full(oof_base.shape, -1)
    oof_score = np.full(n, np.nan)
    oof_pred = np.full(n, -1)
    folds = []
    with threadpool_limits(limits=args.threads):
        public = {name: design(public_frame.text.tolist(), name) for name in METHODS}
        paired = {name: design(pair_frame.text.tolist(), name) for name in METHODS}
        for fold, (dev, test) in enumerate(fold_ids(target, groups, args.folds, args.seed), 1):
            fit_inner, cal_inner = next(fold_ids(target[dev], groups[dev], 4, args.seed + fold))
            fit, cal = dev[fit_inner], dev[cal_inner]
            assert not set(groups[fit]) & set(groups[test])
            assert not set(groups[cal]) & set(groups[test])
            estimators = fit_components(public, paired, pair_frame, target, fit, args.paired_weight)
            calibration = base_scores(estimators, public, cal)
            component_cuts = [threshold_for(target[cal], score) for score in calibration.T]
            blend = calibrator(calibration, target[cal], args.seed + fold)
            cut = threshold_for(target[cal], blend.decision_function(calibration))
            test_base = base_scores(estimators, public, test)
            test_scores = blend.decision_function(test_base)
            test_pred = (test_scores >= cut).astype(int)
            oof_base[test] = test_base
            oof_base_pred[test] = test_base >= component_cuts
            oof_score[test] = test_scores
            oof_pred[test] = test_pred
            if fold == 1:
                thresholds = dict(zip(METHODS, component_cuts)) | {"ensemble": cut}
                with atomic_path(args.results / "crawl_fold.joblib") as temp:
                    joblib.dump(ensemble_bundle(estimators, blend, thresholds), temp, compress=3)
                csv_output(pd.DataFrame({
                    "id": public_frame.id.iloc[test], "score": test_scores, "pred": test_pred,
                }), args.results / "crawl_calibration.csv")
            folds.append({
                "fold": fold, "fit": len(fit), "calibration": len(cal), "test": len(test),
                "cutoff": cut, **metrics(target[test], test_scores, test_pred),
            })
            print("Fold", fold, folds[-1], flush=True)
        assert np.isfinite(oof_base).all() and np.isfinite(oof_score).all() and np.all(oof_pred >= 0)
        final = fit_components(public, paired, pair_frame, target, all_indices, args.paired_weight)
        blend = calibrator(oof_base, target, args.seed)
        final_cutoff = threshold_for(target, blend.decision_function(oof_base))
        thresholds = {name: threshold_for(target, oof_base[:, i]) for i, name in enumerate(METHODS)}
        bundle = ensemble_bundle(final, blend, thresholds | {"ensemble": final_cutoff})
    predictions = pd.DataFrame({"id": public_frame.id, "score": oof_score, "pred": oof_pred})
    official(args.public, predictions, "submission_oof", args.results, 1000)
    for i, name in enumerate(METHODS):
        component = predictions.assign(score=oof_base[:, i], pred=oof_base_pred[:, i])
        official(args.public, component, f"submission_{name}_oof", args.results, 1000)
    with atomic_path(args.output) as temp:
        joblib.dump(bundle, temp, compress=3)
    write_json(args.results / "summary.json", {
        "folds": folds, "aggregate": metrics(target, oof_score, oof_pred),
        "groups": len(set(groups)), "seed": args.seed, "paired_weight": args.paired_weight,
        "threshold": final_cutoff, "artifact": str(args.output),
    })


if __name__ == "__main__":
    main()
