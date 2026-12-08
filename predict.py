import argparse
import csv
from itertools import islice
import json
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from common import atomic_path
from models import Encoder, design


class Detector:
    def __init__(self, artifact, encoder, method="auto", threads=2):
        bundle = joblib.load(artifact)
        if bundle.get("version") != 1:
            raise ValueError("Unsupported detector artifact version")
        self.bundle = bundle
        self.method = bundle["selected"] if method == "auto" else method
        if self.method not in bundle["models"]:
            raise ValueError(f"Method {self.method!r} is unavailable in {artifact}")
        self.threads = threads
        self.encoder_path = encoder
        self.encoder = None

    def _scores(self, method, texts):
        if method == "embedding":
            if self.encoder is None:
                self.encoder = Encoder(self.encoder_path, self.threads)
            matrix = self.encoder.transform(texts)
        else:
            matrix = design(texts, method)
        return self.bundle["models"][method].decision_function(matrix)

    def score(self, texts):
        if not texts:
            return np.empty(0)
        with threadpool_limits(limits=self.threads):
            if self.method == "ensemble":
                matrix = np.column_stack([
                    self._scores(method, texts) for method in self.bundle["ensemble_methods"]
                ])
                scores = self.bundle["models"]["ensemble"].decision_function(matrix)
            else:
                scores = self._scores(self.method, texts)
        if not np.isfinite(scores).all():
            raise ValueError("The detector returned a non-finite score")
        return scores

    def score_all(self, texts):
        with threadpool_limits(limits=self.threads):
            scores = {
                method: self._scores(method, texts)
                for method in self.bundle["models"] if method != "ensemble"
            }
            matrix = np.column_stack([scores[method] for method in self.bundle["ensemble_methods"]])
            scores["ensemble"] = self.bundle["models"]["ensemble"].decision_function(matrix)
        if not all(np.isfinite(values).all() for values in scores.values()):
            raise ValueError("A detector returned a non-finite score")
        return scores

    def predict(self, texts):
        scores = self.score(texts)
        return scores, (scores >= self.bundle["thresholds"][self.method]).astype(int)


def documents(path):
    ids = set()
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}") from exc
            if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not isinstance(row.get("text"), str):
                raise ValueError(f"Expected string id and text on line {line_number}")
            if row["id"] in ids:
                raise ValueError(f"Duplicate id on line {line_number}")
            ids.add(row["id"])
            yield row["id"], row["text"]


def predict_file(detector, input_path, output_path, batch_size):
    rows = documents(input_path)
    with atomic_path(output_path) as temp, temp.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("id", "score", "pred"))
        while batch := list(islice(rows, batch_size)):
            ids, texts = zip(*batch)
            scores, decisions = detector.predict(texts)
            writer.writerows((ident, f"{score:.10g}", int(pred)) for ident, score, pred in zip(ids, scores, decisions))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="artifacts/submission.joblib")
    parser.add_argument("--encoder", default="artifacts/encoder")
    parser.add_argument("--method", default="auto", choices=("auto", "tfidf", "features", "embedding", "ensemble", "confounds", "web"))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=48)
    args = parser.parse_args()
    if min(args.threads, args.batch_size) < 1:
        parser.error("--threads and --batch-size must be positive")
    predict_file(Detector(args.model, args.encoder, args.method, args.threads), args.input, args.output, args.batch_size)


if __name__ == "__main__":
    main()
