import argparse
from collections import Counter
from pathlib import Path
import random
from urllib.parse import urlsplit

from common import SEED, canonical_url, clean_text, fingerprint, read_jsonl, stable_id, write_jsonl
from qwen import Client, add_arguments


MODES = ("rewrite", "topic", "continuation", "summary")


def clip(text, size):
    if len(text) <= size:
        return text
    prefix = text[:size]
    boundary = prefix.rfind(" ")
    return prefix[:boundary] if boundary > size * 0.8 else prefix


def select_sources(path, per_lang, seed):
    rows = list(read_jsonl(path))
    rng = random.Random(seed)
    selected = []
    hosts = Counter()
    for lang in ("en", "ru"):
        candidates = [row for row in rows if row["lang"] == lang and len(row["text"]) >= 750]
        rng.shuffle(candidates)
        index = 0
        for row in candidates:
            host = urlsplit(row["url"]).hostname
            if hosts[host] >= 2:
                continue
            selected.append((row, MODES[index % len(MODES)]))
            hosts[host] += 1
            index += 1
            if index >= per_lang:
                break
    return selected


def generation_task(row, mode):
    raw = clean_text(row["text"])
    paragraphs = [line.strip() for line in raw.splitlines() if len(line.strip()) > 65]
    if paragraphs:
        raw = "\n\n".join(paragraphs)
    human = clip(raw, 1400)
    language = {"ru": "Russian", "en": "English"}[row["lang"]]
    goal = f"Write plain web prose in {language}, about {len(human)} characters long. No headings or lists."
    prefix = ""
    if mode == "rewrite":
        task = f"Rewrite this passage with the same facts and topic.\n<source>\n{human}\n</source>"
    elif mode == "topic":
        seed_text = clip(human, 170)
        task = f"Write a self-contained passage about the topic introduced below. Use your own wording.\n<source>\n{seed_text}\n</source>"
    elif mode == "continuation":
        prefix = clip(human, 240)
        task = (
            "Continue the following opening with the same topic. Return only the continuation. "
            "The opening will be attached to your output.\n"
            f"<source>\n{prefix}\n</source>"
        )
    else:
        task = f"Summarize this source, preserving its main facts.\n<source>\n{clip(raw, 4400)}\n</source>"
    return human, prefix, goal + "\n" + task


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/sources/CC-MAIN-2021-39.jsonl")
    parser.add_argument("--output", type=Path, default=Path("data/raw/qwen_pairs.jsonl"))
    parser.add_argument("--per-lang", type=int, default=32)
    parser.add_argument("--seed", type=int, default=SEED)
    add_arguments(parser)
    args = parser.parse_args()
    source_rows = select_sources(args.source, args.per_lang, args.seed)
    client = Client(args.base_url, args.model, args.delay)
    stored = list(read_jsonl(args.output)) if args.output.exists() else []
    seen = {row["id"] for row in stored}
    skipped = 0
    for source, mode in source_rows:
        ident = stable_id(source["id"], mode, args.model, args.seed)
        if ident in seen:
            continue
        human, prefix, prompt = generation_task(source, mode)
        if len(human) < 420:
            skipped += 1
            continue
        machine = ""
        for attempt in range(2):
            output = clean_text(client.generate(prompt, max_tokens=450, seed=args.seed + attempt))
            if prefix and not output.startswith(prefix):
                output = prefix + " " + output
            if 0.48 <= len(output) / len(human) <= 1.9 and fingerprint(output) != fingerprint(human):
                machine = output
                break
        if not machine:
            skipped += 1
            continue
        row = {
            "id": ident,
            "group_id": stable_id("crawl", canonical_url(source["url"])),
            "human": human,
            "machine": machine,
            "lang": source["lang"],
            "domain": "web",
            "generator": args.model,
            "family": "Qwen",
            "mode": mode,
            "source": source["crawl"],
            "reference": source["wet_path"],
            "url": source["url"],
            "prompt": prompt,
            "ood": False,
        }
        stored.append(row)
        write_jsonl(args.output, stored)
        print(f"Qwen accepted {len(stored)} / {len(source_rows)} ({source['lang']}, {mode})", flush=True)
    print(dict(Counter((row["lang"], row["mode"]) for row in stored)), "skipped", skipped, flush=True)


if __name__ == "__main__":
    main()
