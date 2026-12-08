import argparse
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits

from common import atomic_path, write_json
from models import Encoder, design, fit_classifier
from predict import Detector
from train import sample_weights, threshold_for


def metrics(labels, score, pred):
    y = np.asarray(labels)
    if len(y) == 0:
        return {"n": 0}
    d = {"n": len(y), "n_llm": int(y.sum()), "predicted_llm": float(np.mean(pred))}
    if len(np.unique(y)) < 2:
        return d
    fpr, tpr, _ = roc_curve(y, score)
    return {
        **d, "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "tpr_at_fpr_1pct": float(tpr[fpr <= 0.01].max()),
        "f1": float(f1_score(y, pred)),
        "fpr": float(np.asarray(pred)[y == 0].mean()),
        "tpr": float(np.asarray(pred)[y == 1].mean()),
    }


def all_scores(detector, texts, size=48):
    chunks = [detector.predict(texts[start:start + size]) for start in range(0, len(texts), size)]
    if not chunks:
        return np.empty(0), np.empty(0, dtype=int)
    return tuple(np.concatenate(parts) for parts in zip(*chunks))


def all_local_predictions(detector, texts, batch_size=48):
    parts = {method: [] for method in detector.bundle["models"]}
    for start in range(0, len(texts), batch_size):
        chunk = detector.score_all(texts[start:start + batch_size])
        for method, scores in chunk.items():
            parts[method].append(scores)
    results = {}
    for method, pieces in parts.items():
        scores = np.concatenate(pieces) if pieces else np.empty(0)
        results[method] = scores, (scores >= detector.bundle["thresholds"][method]).astype(int)
    return results


def prediction_frame(frame, scores, cutoff):
    return pd.DataFrame({"id": frame.id.to_numpy(), "score": scores, "pred": (scores >= cutoff).astype(int)})


def csv_output(frame, path):
    with atomic_path(path) as temp:
        frame.to_csv(temp, index=False)


def official(path, frame, method, directory, bootstraps):
    predictions = directory / f"public_{method}.csv"
    csv_output(frame, predictions)
    checked = subprocess.run([
        sys.executable, "-B", "evaluate.py", "--labels", str(path), "--predictions", str(predictions),
        "--n_boot", str(bootstraps), "--out", str(directory / f"public_{method}.json"),
    ], check=True, capture_output=True, text=True)
    print(method, checked.stdout.strip().replace("\n", " "), flush=True)


def judge_threshold(path, corpus):
    raw = pd.read_csv(path, dtype={"id": str})[["id", "score"]]
    val = corpus[corpus.split == "val"].merge(raw, on="id", validate="one_to_one")
    if len(val) != int((corpus.split == "val").sum()):
        raise ValueError("Missing validation scores for the zero-shot judge")
    return threshold_for(val.label, val.score, sample_weights(val, positive_share=0.24))


def error_examples(public, score, pred):
    rows = public[["id", "text", "label", "lang", "generator"]].copy()
    rows["score"], rows["pred"] = score, pred
    errors = []
    for label in (0, 1):
        wrong = rows[(rows.label == label) & (rows.pred != label)]
        for row in wrong.sort_values("score", ascending=bool(label)).head(6).itertuples():
            text = " ".join(row.text.split())[:300]
            text = re.sub(r"\b\S+@\S+\.\S+\b", "[email]", text)
            errors.append({
                "id": row.id, "label": int(row.label), "lang": row.lang, "generator": row.generator,
                "score": float(row.score), "excerpt": text,
            })
    return errors


def benchmark(args, corpus):
    public = pd.read_parquet(args.public)
    detector = Detector(args.model, args.encoder, threads=args.threads)
    result = {}
    for method, (score, pred) in all_local_predictions(detector, public.text.tolist()).items():
        predictions = pd.DataFrame({"id": public.id, "score": score, "pred": pred})
        official(args.public, predictions, method, args.output, args.bootstrap)
        result[method] = metrics(public.label, score, pred)
        if method == detector.method:
            write_json(args.output / "errors.json", error_examples(public, score, pred))
    if args.judge_public and args.judge_corpus:
        threshold = judge_threshold(args.judge_corpus, corpus)
        judge = pd.read_csv(args.judge_public, dtype={"id": str})[["id", "score"]]
        joined = public[["id"]].merge(judge, on="id", how="left", validate="one_to_one")
        if joined.score.isna().any():
            raise ValueError("Missing public judge scores")
        scores = joined.score.to_numpy()
        preds = prediction_frame(public, scores, threshold)
        official(args.public, preds, "judge", args.output, args.bootstrap)
        result["judge"] = {**metrics(public.label, scores, preds.pred), "threshold": threshold}
    write_json(args.output / "public_summary.json", result)


def robustness(args, corpus):
    base = Detector(args.model, args.encoder, threads=args.threads)
    frames = {"test": corpus[corpus.split == "test"]}
    if (corpus.split == "ood").any():
        frames["ood"] = corpus[corpus.split == "ood"]
    if args.variations:
        variations = pd.concat([pd.read_parquet(path) for path in args.variations], ignore_index=True)
        for name, rows in variations.groupby("variant"):
            frames[name] = rows
    result = {}
    for split, frame in frames.items():
        predictions = all_local_predictions(base, frame.text.tolist())
        for method, (score, pred) in predictions.items():
            result.setdefault(split, {})[method] = metrics(frame.label, score, pred)
            if split == "test":
                selection = frame.length.to_numpy() < 1000
                result.setdefault("short", {})[method] = metrics(frame.label[selection], score[selection], pred[selection])
            if split == "ood":
                for domain in frame.domain.unique():
                    selection = frame.domain == domain
                    result.setdefault(f"ood_{domain}", {})[method] = metrics(frame.label[selection], score[selection], pred[selection])
    if args.judge_corpus:
        threshold = judge_threshold(args.judge_corpus, corpus)
        judge = pd.read_csv(args.judge_corpus, dtype={"id": str})[["id", "score"]]
        for split, frame in frames.items():
            source = judge
            if split not in ("test", "ood") and args.judge_variations:
                source = pd.read_csv(args.judge_variations, dtype={"id": str})[["id", "score"]]
            merged = frame.merge(source, on="id", how="left", validate="one_to_one")
            if merged.score.notna().all():
                result[split]["judge"] = metrics(merged.label, merged.score, merged.score >= threshold)
                if split == "test":
                    subset = merged[merged.length < 1000]
                    result["short"]["judge"] = metrics(subset.label, subset.score, subset.score >= threshold)
                if split == "ood":
                    for domain, subset in merged.groupby("domain"):
                        result[f"ood_{domain}"]["judge"] = metrics(subset.label, subset.score, subset.score >= threshold)
    write_json(args.output / "robustness.json", result)


def leave_generator_out(args, corpus):
    base = Detector(args.model, args.encoder, threads=args.threads)
    methods = [method for method in ("tfidf", "features", "embedding") if method in base.bundle["models"]]
    frame = corpus[corpus.split.isin(["train", "val", "test"])].reset_index(drop=True)
    labels = frame.label.to_numpy()
    texts = frame.text.tolist()
    generator = frame.generator.to_numpy()
    spl = frame.split.to_numpy()
    counts = frame[(frame.label == 1) & (frame.split == "test")].generator.value_counts()
    scores_by_generator = {name: {} for name in counts[counts >= 4].index}
    with threadpool_limits(limits=args.threads):
        for method in methods:
            if method == "embedding":
                matrix = Encoder(args.encoder, args.threads).transform(texts)
            else:
                matrix = design(texts, method)
            for held_out in scores_by_generator:
                print(f"LOGO {held_out} {method}", flush=True)
                train = np.flatnonzero((spl == "train") & (generator != held_out))
                val = np.flatnonzero((spl == "val") & (generator != held_out))
                test = np.flatnonzero((spl == "test") & ((labels == 0) | (generator == held_out)))
                if method == "tfidf":
                    matrices = [[matrix[i] for i in part] for part in (train, val, test)]
                else:
                    matrices = [matrix[part] for part in (train, val, test)]
                fitted = fit_classifier(method, matrices[0], labels[train], sample_weights(frame.iloc[train]))
                val_scores = fitted.decision_function(matrices[1])
                cutoff = threshold_for(labels[val], val_scores, sample_weights(frame.iloc[val], positive_share=0.24))
                test_scores = fitted.decision_function(matrices[2])
                scores_by_generator[held_out][method] = metrics(labels[test], test_scores, test_scores >= cutoff)
    if args.judge_corpus:
        judge = pd.read_csv(args.judge_corpus, dtype={"id": str})[["id", "score"]]
        joined = frame.merge(judge, on="id", how="left", validate="one_to_one")
        for held_out, results in scores_by_generator.items():
            validation = joined[(joined.split == "val") & (joined.generator != held_out)]
            test = joined[(joined.split == "test") & ((joined.label == 0) | (joined.generator == held_out))]
            if validation.score.notna().all() and test.score.notna().all():
                cutoff = threshold_for(validation.label, validation.score, sample_weights(validation, positive_share=0.24))
                results["judge"] = metrics(test.label, test.score, test.score >= cutoff)
    write_json(args.output / "leave_generator_out.json", scores_by_generator)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("benchmark", "robustness", "logo"))
    parser.add_argument("--corpus", default="data/corpus.parquet")
    parser.add_argument("--public", default="public.parquet")
    parser.add_argument("--model", default="artifacts/detector.joblib")
    parser.add_argument("--encoder", default="artifacts/encoder")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--judge-public", type=Path)
    parser.add_argument("--judge-corpus", type=Path)
    parser.add_argument("--variations", type=Path, nargs="+")
    parser.add_argument("--judge-variations", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--bootstrap", type=int, default=300)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    {"benchmark": benchmark, "robustness": robustness, "logo": leave_generator_out}[args.task](args, pd.read_parquet(args.corpus))


if __name__ == "__main__":
    main()
