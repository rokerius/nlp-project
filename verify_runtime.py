import argparse
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

from common import SEED, read_jsonl, write_json, write_jsonl


def run(input_path, output_path, args):
    command = [
        sys.executable, "-B", "predict.py", "--input", str(input_path), "--output", str(output_path),
        "--model", args.model, "--encoder", args.encoder, "--threads", str(args.threads),
    ]
    started = time.monotonic()
    subprocess.run(command, check=True)
    return time.monotonic() - started


def predictions(path, ids):
    frame = pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
    assert frame.columns.tolist() == ["id", "score", "pred"]
    assert frame.id.tolist() == ids
    assert np.isfinite(frame.score.to_numpy()).all() and frame.pred.isin((0, 1)).all()
    return frame


def check_repeat(input_path, ids, args):
    first_path = input_path.with_suffix(".first.csv")
    second_path = input_path.with_suffix(".second.csv")
    run(input_path, first_path, args)
    run(input_path, second_path, args)
    first = predictions(first_path, ids)
    second = predictions(second_path, ids)
    diff = float(np.abs(first.score - second.score).max())
    same = bool(first.pred.equals(second.pred))
    assert diff <= 1e-3 and same, (diff, same)
    return {
        "max_repeated_score_diff": diff, "same_pred": same,
        "same_csv": first_path.read_bytes() == second_path.read_bytes(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", default="public.parquet")
    parser.add_argument("--sample", default="sample_input.jsonl")
    parser.add_argument("--model", default="artifacts/detector.joblib")
    parser.add_argument("--encoder", default="artifacts/encoder")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("results/runtime.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    public = pd.read_parquet(args.public, columns=["id", "text"])
    data = public.sample(n=3000, random_state=SEED)
    sample = list(read_jsonl(args.sample))
    stress = sample + [
        {"id": "0000", "text": ""},
        {"id": "one-char", "text": "я"},
        {"id": "long-650k", "text": ("Короткая тестовая строка. " * 30_000)[:650_000]},
    ]
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix="runtime-") as temp:
        directory = Path(temp)
        benchmark, full, small = (directory / f"{name}.jsonl" for name in ("benchmark", "full", "small"))
        write_jsonl(benchmark, data.to_dict("records"))
        write_jsonl(full, public.to_dict("records"))
        write_jsonl(small, stress)
        output_path = directory / "benchmark.csv"
        elapsed = run(benchmark, output_path, args)
        rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        predictions(output_path, data.id.tolist())
        repeat = check_repeat(full, public.id.tolist(), args)
        check_repeat(small, [row["id"] for row in stress], args)
    peak_mib = rss / (1024 ** 2 if sys.platform == "darwin" else 1024)
    result = {"n_docs": len(data), "seconds": elapsed, "peak_child_rss_mib": peak_mib,
              "threads": args.threads, "repeat_docs": len(public), **repeat,
              "stress_docs": len(stress), "device": "CPU",
              "platform": f"{platform.system()} {platform.machine()}"}
    write_json(args.output, result)
    print(result, flush=True)
    if elapsed > 1800 or peak_mib > 64 * 1024:
        raise RuntimeError("The offline run exceeded the assignment's hardware or time limit")


if __name__ == "__main__":
    main()
