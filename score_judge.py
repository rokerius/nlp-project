import argparse
from contextlib import contextmanager
import csv
import fcntl
import json
import math
from pathlib import Path

from common import atomic_path, fingerprint, read_jsonl, stable_id
from qwen import Client, JUDGE_SYSTEM, add_arguments


def load_documents(path, split):
    if path.suffix == ".parquet":
        import pandas as pd
        columns = ["id", "text"] + (["split"] if split else [])
        frame = pd.read_parquet(path, columns=columns)
        if split:
            frame = frame[frame.split.isin(split)]
        return frame[["id", "text"]].to_dict("records")
    return list(read_jsonl(path))


@contextmanager
def checkpoint(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        handle.seek(0)
        cached = {}
        for line in handle:
            row = json.loads(line)
            cached[row["key"]] = float(row["score"])
        yield cached, handle


def score(client, docs, cache, batch_size):
    version = stable_id(client.model, JUDGE_SYSTEM, "v1")
    keys = [stable_id(row["id"], fingerprint(row["text"]), version) for row in docs]
    with checkpoint(cache) as (known, out):
        needed = [(key, row["text"]) for key, row in zip(keys, docs) if key not in known]
        print(f"Judge needs {len(needed)} of {len(docs)} scores", flush=True)
        for start in range(0, len(needed), batch_size):
            batch = needed[start:start + batch_size]
            values = client.judge([text for _, text in batch])
            if not all(math.isfinite(value) for value in values):
                raise ValueError("Non-finite Qwen score")
            for (key, _), value in zip(batch, values):
                known[key] = value
                out.write(json.dumps({"key": key, "score": value}, allow_nan=False) + "\n")
            out.flush()
            done = start + len(batch)
            if start == 0 or done == len(needed) or (start // batch_size) % 25 == 0:
                print(f"Qwen scored {done}/{len(needed)}", flush=True)
        return [known[key] for key in keys]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", nargs="+")
    parser.add_argument("--cache", type=Path, default=Path("results/judge_cache.jsonl"))
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.0)
    add_arguments(parser)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    docs = [doc for path in args.input for doc in load_documents(path, args.split)]
    if len({doc["id"] for doc in docs}) != len(docs):
        parser.error("input document IDs must be unique")
    client = Client(args.base_url, args.model, args.delay)
    values = score(client, docs, args.cache, args.batch_size)
    with atomic_path(args.output) as temp, temp.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("id", "score", "pred"))
        writer.writerows((row["id"], value, int(value >= args.threshold)) for row, value in zip(docs, values))


if __name__ == "__main__":
    main()
