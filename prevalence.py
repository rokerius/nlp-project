import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from tldextract import TLDExtract

from common import SEED, atomic_path, canonical_url, fingerprint, read_jsonl, registrable_domain, write_json
from experiments import all_scores
from predict import Detector


def calibrate(public, detector, predictions):
    if predictions is None:
        _, decisions = all_scores(detector, public.text.tolist())
        rows = public.assign(pred=decisions)
    else:
        decisions = pd.read_csv(predictions, dtype={"id": str})[["id", "pred"]]
        rows = decisions.merge(public[["id", "lang", "label"]], on="id", how="left", validate="one_to_one")
        if rows.empty or rows.label.isna().any() or not rows.pred.isin((0, 1)).all():
            raise ValueError("Calibration predictions must contain valid, unique public IDs and binary decisions")
    values = {}
    for lang, group in rows.groupby("lang"):
        human = group[group.label == 0].pred
        llm = group[group.label == 1].pred
        if min(len(human), len(llm)) < 10:
            continue
        values[lang] = {
            "n_human": len(human), "n_llm": len(llm), "fp": int(human.sum()), "tp": int(llm.sum()),
            "fpr": float(human.mean()), "tpr": float(llm.mean()),
        }
    return values


def cached_replicates(calibration, rng, repeats):
    hits = calibration["tp"], calibration["fp"]
    sizes = calibration["n_llm"], calibration["n_human"]
    return [rng.beta(k + 0.5, n - k + 0.5, size=repeats) for k, n in zip(hits, sizes)]


def estimate(frame, calibration, tpr_draw, fpr_draw, rng):
    n = len(frame)
    raw = float(frame.pred.mean())
    fpr, tpr = calibration["fpr"], calibration["tpr"]
    if tpr <= fpr:
        return {"n_docs": n, "raw_share": raw, "corrected_share": None, "ci_low": 0.0, "ci_high": 1.0}
    corrected = float(np.clip((raw - fpr) / (tpr - fpr), 0.0, 1.0))


    clusters = frame.groupby("wet_path").pred.agg(["sum", "size"]).to_numpy()
    repeats = len(tpr_draw)
    indices = rng.integers(len(clusters), size=(repeats, len(clusters)))
    resampled = clusters[indices].sum(axis=1)
    observed = rng.beta(resampled[:, 0] + 0.5, resampled[:, 1] - resampled[:, 0] + 0.5)
    denominator = tpr_draw - fpr_draw
    if (denominator <= 0).mean() >= 0.025:
        low, high = 0.0, 1.0
    else:
        valid = denominator > 0
        adjusted = np.clip((observed[valid] - fpr_draw[valid]) / denominator[valid], 0.0, 1.0)
        low, high = np.quantile(adjusted, [0.025, 0.975])
        low, high = min(float(low), corrected), max(float(high), corrected)
    return {"n_docs": n, "raw_share": raw, "corrected_share": corrected, "ci_low": low, "ci_high": high}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crawl", type=Path, default=Path("data/crawl"))
    parser.add_argument("--corpus", default="data/corpus.parquet")
    parser.add_argument("--public", default="public.parquet")
    parser.add_argument("--public-predictions", type=Path, help="Calibration predictions for public IDs")
    parser.add_argument("--model", default="artifacts/detector.joblib")
    parser.add_argument("--encoder", default="artifacts/encoder")
    parser.add_argument("--method", default="auto")
    parser.add_argument("--output", type=Path, default=Path("cc_share.csv"))
    parser.add_argument("--metadata", type=Path, default=Path("results/cc_metadata.json"))
    parser.add_argument("--top-domains", type=int, default=12)
    parser.add_argument("--bootstrap", type=int, default=3000)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    public = pd.read_parquet(args.public)
    corpus = pd.read_parquet(args.corpus, columns=["id", "url"])
    excluded_url = set(corpus.url.map(canonical_url)) | set(public.url.map(canonical_url))
    excluded_url.discard("")
    excluded_text = set(public.text.map(fingerprint)) | set(corpus.id)
    rows = [
        row for path in sorted(args.crawl.glob("CC-MAIN-*.jsonl")) for row in read_jsonl(path)
        if canonical_url(row["url"]) not in excluded_url and fingerprint(row["text"]) not in excluded_text
    ]
    if not rows:
        raise ValueError("No sampled Common Crawl records")
    data = pd.DataFrame(rows)
    extract = TLDExtract(cache_dir=None, suffix_list_urls=(), include_psl_private_domains=True)
    data["domain"] = data.url.map(lambda url: registrable_domain(extract, url))
    domains = [name for name, _ in Counter(data.domain).most_common(args.top_domains) if name]
    detector = Detector(args.model, args.encoder, args.method, args.threads)
    calibration = calibrate(public, detector, args.public_predictions)
    _, data["pred"] = all_scores(detector, data.text.tolist())
    rng = np.random.default_rng(args.seed)
    report = []
    for (year, lang), group in data.groupby(["year", "lang"], sort=True):
        if lang not in calibration:
            continue
        tpr_draw, fpr_draw = cached_replicates(calibration[lang], rng, args.bootstrap)
        for domain in ["all", *domains]:
            part = group if domain == "all" else group[group.domain == domain]
            if part.empty:
                continue
            report.append({
                "year": int(year), "lang": lang, "domain": domain,
                **estimate(part, calibration[lang], tpr_draw, fpr_draw, rng),
            })
    with atomic_path(args.output) as temp:
        pd.DataFrame(report).to_csv(temp, index=False, float_format="%.8f")
    write_json(args.metadata, {
        "method": detector.method,
        "model": str(args.model),
        "threshold": detector.bundle["thresholds"][detector.method],
        "calibration": calibration,
        "calibration_predictions": str(args.public_predictions) if args.public_predictions else None,
        "crawls": sorted(data.crawl.unique()),
        "rows_scored": len(data),
        "domains": domains,
        "seed": args.seed,
        "interval_replicates": args.bootstrap,
    })
    print(f"Estimated {len(report)} strata on {len(data)} documents", flush=True)


if __name__ == "__main__":
    main()
