import argparse
from pathlib import Path

import pandas as pd

from common import SEED, atomic_path, clean_text, fingerprint, read_jsonl, stable_id, write_jsonl
from generate_pairs import clip
from qwen import Client, add_arguments


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="data/corpus.parquet")
    parser.add_argument("--output", type=Path, default=Path("data/variations.parquet"))
    parser.add_argument("--cache", type=Path, default=Path("data/raw/variants.jsonl"))
    parser.add_argument("--per-cell", type=int, default=8)
    parser.add_argument("--seed", type=int, default=SEED)
    add_arguments(parser)
    args = parser.parse_args()
    corpus = pd.read_parquet(args.corpus)
    candidates = corpus[(corpus.split == "test") & (corpus.length >= 450)].copy()
    candidates["rank"] = candidates.id.map(lambda ident: stable_id(args.seed, ident))
    rows = candidates.sort_values("rank").groupby(["lang", "label"], sort=True).head(args.per_cell)
    cache = list(read_jsonl(args.cache)) if args.cache.exists() else []
    known = {row["id"] for row in cache}
    client = Client(args.base_url, args.model, args.delay)
    for row in rows.itertuples():
        variant = "llm_paraphrase" if row.label else "human_copy_edit"
        identity = stable_id(row.id, variant, args.model)
        if identity in known:
            continue
        text = clip(row.text, 1200)
        language = {"en": "English", "ru": "Russian"}[row.lang]
        instruction = (
            "Paraphrase the passage, preserving its facts and language."
            if row.label else
            "Copy-edit the human passage. Fix punctuation, typos and grammar only. Preserve sentence order, vocabulary and authorial voice."
        )
        prompt = f"{instruction} Return plain {language} prose of similar length.\n<source>\n{text}\n</source>"
        changed = clean_text(client.generate(prompt, max_tokens=360, seed=args.seed))
        if len(changed) < 0.42 * len(text) or len(changed) > 1.85 * len(text):
            print(f"Skipped {variant}: length mismatch", flush=True)
            continue
        if fingerprint(changed) == fingerprint(text):
            print(f"Skipped {variant}: text unchanged", flush=True)
            continue
        shared = {"parent_id": row.id, "lang": row.lang, "label": int(row.label), "group_id": row.group_id}
        cache.extend([
            {**shared, "id": stable_id(identity, "before"), "variant": variant + "_original",
             "text": text, "length": len(text), "editing_model": "", "prompt": ""},
            {**shared, "id": identity, "variant": variant, "text": changed,
             "length": len(changed), "editing_model": args.model, "prompt": prompt},
        ])
        write_jsonl(args.cache, cache)
        print(variant, row.lang, len(cache) // 2, flush=True)
    with atomic_path(args.output) as temp:
        pd.DataFrame(cache).to_parquet(temp, index=False)


if __name__ == "__main__":
    main()
