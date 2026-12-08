import argparse
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
import re

import pandas as pd

from common import SEED, atomic_path, canonical_url, fingerprint, read_jsonl, stable_id, write_json


WORDS = re.compile(r"[^\W_]+", re.UNICODE)


def simhash(text):
    words = WORDS.findall(text[:5000].casefold())
    if len(words) < 30:
        return None
    votes = [0] * 64
    for left, right in set(zip(words, words[1:])):
        token = int(stable_id(left, right)[-16:], 16)
        for index in range(64):
            votes[index] += 1 if token & (1 << index) else -1
    return sum(1 << index for index, votes_for_bit in enumerate(votes) if votes_for_bit > 0)


class NearDuplicates:
    def __init__(self):
        self.bands = defaultdict(list)

    def match(self, signature):
        if signature is None:
            return None
        for band in range(4):
            key = (band, (signature >> (16 * band)) & 65535)
            for previous, value in self.bands.get(key, ()):
                if (signature ^ previous).bit_count() <= 3:
                    return value
        return None

    def add(self, signature, value):
        if signature is not None:
            for band in range(4):
                key = (band, (signature >> (16 * band)) & 65535)
                self.bands[key].append((signature, value))


def load_pairs(directory):
    m4 = sorted((directory / "m4").glob("*.jsonl"))
    roots = sorted(directory.glob("*_pairs.jsonl"))
    if not m4 and not roots:
        raise FileNotFoundError(f"No raw pairs under {directory}")
    return chain.from_iterable(read_jsonl(path) for path in [*roots, *m4])


def assemble(pairs, public, seed):
    public_text = set(public["text"].map(fingerprint))
    public_urls = set(public["url"].map(canonical_url)) - {""}
    public_near = NearDuplicates()
    for text in public["text"]:
        public_near.add(simhash(text), True)

    pairs = sorted(pairs, key=lambda p: (not p["ood"], p["id"]))
    known_humans = {}
    known_machine = set()
    group_urls = {}
    group_meta = {}
    group_near = NearDuplicates()
    dropped = Counter()
    docs = []
    for pair in pairs:
        human, machine = pair["human"], pair["machine"]
        human_id, machine_id = fingerprint(human), fingerprint(machine)
        url = canonical_url(pair["url"])
        human_signature = simhash(human)
        if {human_id, machine_id} & public_text or (url and url in public_urls):
            dropped["public_exact_or_url"] += 1
            continue
        if public_near.match(human_signature) or public_near.match(simhash(machine)):
            dropped["public_near_duplicate"] += 1
            continue
        if machine_id in known_machine or machine_id in known_humans or human_id in known_machine:
            dropped["corpus_duplicate_or_conflict"] += 1
            continue
        group = (
            known_humans.get(human_id)
            or group_urls.get(url)
            or group_near.match(human_signature)
            or pair["group_id"]
        )
        if url:
            group_urls[url] = group
        group_near.add(human_signature, group)
        known_machine.add(machine_id)
        first_human = human_id not in known_humans
        known_humans[human_id] = group
        group_meta.setdefault(group, (pair["lang"], pair["domain"], pair["ood"]))
        base = {key: pair[key] for key in ("lang", "domain", "source", "url")}
        base["group_id"] = group
        if first_human:
            docs.append({
                **base, "id": human_id, "text": human, "length": len(human), "label": 0,
                "generator": "human", "family": "human", "mode": "human",
                "pair_id": pair["id"], "prompt": "", "reference": pair["reference"],
            })
        docs.append({
            **base, "id": machine_id, "text": machine, "length": len(machine), "label": 1,
            "generator": pair["generator"], "family": pair["family"], "mode": pair["mode"],
            "pair_id": pair["id"], "prompt": pair["prompt"], "reference": pair["reference"],
        })

    strata = defaultdict(list)
    for group, (lang, domain, ood) in group_meta.items():
        strata[(lang, domain, ood)].append(group)
    assigned = {}
    for (_, _, ood), groups in strata.items():
        groups.sort(key=lambda group: stable_id(seed, group))
        edge = max(1, round(len(groups) * 0.2)) if len(groups) >= 5 else 0
        for index, group in enumerate(groups):
            assigned[group] = "ood" if ood else "test" if index < edge else "val" if index < 2 * edge else "train"

    frame = pd.DataFrame.from_records(docs)
    frame["split"] = frame["group_id"].map(assigned)
    assert frame.id.is_unique and frame.groupby("group_id").split.nunique().eq(1).all()
    assert all(frame.loc[frame.split == split, "label"].nunique() == 2 for split in ("train", "val", "test"))
    return frame.sort_values("id").reset_index(drop=True), dict(dropped)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--public", default="public.parquet")
    parser.add_argument("--output", type=Path, default=Path("data/corpus.parquet"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    public = pd.read_parquet(args.public, columns=["text", "url"])
    corpus, dropped = assemble(load_pairs(args.raw), public, args.seed)
    with atomic_path(args.output) as temp:
        corpus.to_parquet(temp, index=False)
    write_json(args.output.with_suffix(".json"), {
        "seed": args.seed,
        "documents": len(corpus),
        "groups": int(corpus.group_id.nunique()),
        "excluded_pairs": dropped,
        "by_split": corpus.split.value_counts().to_dict(),
        "by_language": corpus.lang.value_counts().to_dict(),
        "by_generator": corpus.generator.value_counts().to_dict(),
        "by_mode": corpus["mode"].value_counts().to_dict(),
        "by_domain": corpus.domain.value_counts().to_dict(),
    })
    print(corpus.groupby(["split", "lang", "label"]).size().to_string(), flush=True)


if __name__ == "__main__":
    main()
