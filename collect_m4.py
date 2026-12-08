import argparse
import json
from pathlib import Path
import random
from urllib.request import urlopen

from common import SEED, clean_text, fingerprint, stable_id, write_jsonl


REVISION = "628bf0fcb2e8c6b7ffa71fd1af6be413aced8f7d"
BASE = f"https://raw.githubusercontent.com/mbzuai-nlp/M4/{REVISION}/data/"
FILES = {
    "russian_chatGPT": ("ru", "ruATD", "ChatGPT", "OpenAI"),
    "russian_davinci": ("ru", "ruATD", "text-davinci-003", "OpenAI"),
    "wikipedia_chatgpt": ("en", "wikipedia", "ChatGPT", "OpenAI"),
    "wikipedia_bloomz": ("en", "wikipedia", "BLOOMZ", "BLOOM"),
    "wikipedia_cohere": ("en", "wikipedia", "Cohere", "Cohere"),
    "wikipedia_dolly": ("en", "wikipedia", "Dolly-v2", "Pythia"),
    "wikihow_chatGPT": ("en", "wikihow", "ChatGPT", "OpenAI"),
    "wikihow_bloomz": ("en", "wikihow", "BLOOMZ", "BLOOM"),
    "reddit_chatGPT": ("en", "forum", "ChatGPT", "OpenAI"),
    "reddit_bloomz": ("en", "forum", "BLOOMZ", "BLOOM"),
    "arxiv_chatGPT": ("en", "science", "ChatGPT", "OpenAI"),
}
OOD = {"forum", "science"}


def paired_rows(name, limit, scan, seed):
    lang, domain, generator, family = FILES[name]
    rng = random.Random(stable_id(name, seed))
    url = BASE + name + ".jsonl"
    eligible = 0
    selected = []
    seen = set()
    with urlopen(url, timeout=35) as source:
        for index, line in enumerate(source):
            if index >= scan:
                break
            row = json.loads(line)
            human = row.get("human_text") or row.get("text")
            machine = row.get("machine_text") or row.get("machine_abstract")
            if not isinstance(human, str) or not isinstance(machine, str):
                continue
            human, machine = clean_text(human), clean_text(machine)
            if min(len(human), len(machine)) < 220 or max(len(human), len(machine)) > 10_000:
                continue
            if not 0.50 <= len(machine) / len(human) <= 2.0:
                continue
            human_hash, machine_hash = fingerprint(human), fingerprint(machine)
            if human_hash == machine_hash or human_hash in seen:
                continue
            seen.add(human_hash)
            eligible += 1
            sample = {
                "id": stable_id("m4", name, index),
                "group_id": stable_id("m4", human_hash),
                "human": human,
                "machine": machine,
                "lang": lang,
                "domain": domain,
                "generator": generator,
                "family": family,
                "mode": "m4_original_prompt",
                "source": "M4",
                "reference": f"{url}#L{index + 1}",
                "url": "",
                "prompt": str(row.get("prompt") or ""),
                "ood": domain in OOD,
            }
            rank = rng.randrange(eligible)
            if len(selected) < limit:
                selected.append(sample)
            elif rank < limit:
                selected[rank] = sample
    return sorted(selected, key=lambda row: row["id"]), eligible


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/raw/m4"))
    parser.add_argument("--per-file", type=int, default=240)
    parser.add_argument("--ood-per-file", type=int, default=80)
    parser.add_argument("--scan", type=int, default=1300)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--files", choices=sorted(FILES), nargs="+")
    args = parser.parse_args()
    for name in args.files or FILES:
        path = args.output / f"{name}.jsonl"
        if path.exists():
            print(f"{name}: cached", flush=True)
            continue
        limit = args.ood_per_file if FILES[name][1] in OOD else args.per_file
        rows, eligible = paired_rows(name, limit, args.scan, args.seed)
        if not rows:
            raise RuntimeError(f"No paired M4 data found in {name}")
        write_jsonl(path, rows)
        print(f"{name}: kept {len(rows)} of {eligible} length-matched pairs", flush=True)


if __name__ == "__main__":
    main()
