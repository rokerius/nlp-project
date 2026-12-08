import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import write_json
from experiments import all_local_predictions, metrics
from models import MARKDOWN
from predict import Detector
from train import sample_weights


def profile(frame):
    frame = frame.assign(markdown=frame.text.map(lambda text: bool(MARKDOWN.search(text))))
    result = {}
    for (lang, label), rows in frame.groupby(["lang", "label"]):
        result[f"{lang}:{label}"] = {
            "n": len(rows),
            "median_length": float(rows.length.median()),
            "markdown_share": float(rows.markdown.mean()),
        }
    return result


def matched_pairs(frame):
    selection = []
    has_markdown = frame.text.map(lambda text: bool(MARKDOWN.search(text)))
    frame = frame.assign(markdown=has_markdown)
    for _, group in frame.groupby("group_id"):
        human = group[group.label == 0]
        generated = group[group.label == 1]
        if human.empty or generated.empty:
            continue
        first = human.iloc[0]
        same_format = generated[generated.markdown == first.markdown].copy()
        same_format["distance"] = np.abs(np.log((same_format.length + 1) / (first.length + 1)))
        eligible = same_format[same_format.distance <= np.log(1.2)]
        if not eligible.empty:
            selection.extend((first.name, eligible.distance.idxmin()))
    return frame.loc[selection]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="data/corpus.parquet")
    parser.add_argument("--public", default="public.parquet")
    parser.add_argument("--model", default="artifacts/detector.joblib")
    parser.add_argument("--encoder", default="artifacts/encoder")
    parser.add_argument("--output", type=Path, default=Path("results/controls.json"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    corpus = pd.read_parquet(args.corpus)
    public = pd.read_parquet(args.public)
    train = corpus[corpus.split == "train"].copy()
    train["weight"] = sample_weights(train)
    weighted = {}
    for field in ("lang", "domain"):
        weighted[field] = {
            str(key): part[part.label == 1].weight.sum() / part.weight.sum()
            for key, part in train.groupby(field)
        }
    test = corpus[corpus.split == "test"]
    match = matched_pairs(test)
    controls = {}
    detector = Detector(args.model, args.encoder, threads=args.threads)
    if not match.empty:
        for method, (score, pred) in all_local_predictions(detector, match.text.tolist()).items():
            controls[method] = metrics(match.label, score, pred)
    write_json(args.output, {
        "corpus": profile(corpus), "public": profile(public),
        "training_weighted_positive_share": weighted,
        "matched_n": len(match), "matched_method_metrics": controls,
    })
    print(f"Tested {len(match) // 2} matched pairs", flush=True)


if __name__ == "__main__":
    main()
