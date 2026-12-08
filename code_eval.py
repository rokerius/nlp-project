import argparse
import gzip
import html
import json
from pathlib import Path
import re
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from common import SEED, atomic_path, clean_text, read_jsonl, stable_id, write_jsonl
from generate_pairs import clip
from qwen import Client, add_arguments


BLOCK = re.compile(r"<pre\b[^>]*>(.*?)</pre>", re.I | re.S)
TAG = re.compile(r"<[^>]+>")


def initial_questions(site):
    query = urlencode({
        "site": site, "pagesize": 40, "sort": "votes", "order": "desc", "tagged": "python",
        "fromdate": 1546300800, "todate": 1609459199, "filter": "withbody",
    })
    req = Request(
        f"https://api.stackexchange.com/2.3/questions?{query}",
        headers={"User-Agent": "university-llm-detector/1.0"},
    )
    with urlopen(req, timeout=20) as response:
        blob = response.read()
        if response.headers.get("Content-Encoding") == "gzip":
            blob = gzip.decompress(blob)
    return json.loads(blob)["items"]


def passages(row):
    block = BLOCK.search(row["body"])
    if block is None:
        return None
    code = html.unescape(TAG.sub("", block.group(1))).strip()
    prose = html.unescape(TAG.sub(" ", BLOCK.sub(" ", row["body"])))
    prose = re.sub(r"\s+", " ", prose).strip()
    if not 300 <= len(prose) <= 2500 or not 30 <= len(code) <= 1100:
        return None
    return clip(prose, 1200), code


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/code_ood.parquet"))
    parser.add_argument("--cache", type=Path, default=Path("data/raw/code_ood.jsonl"))
    parser.add_argument("--per-lang", type=int, default=6)
    add_arguments(parser)
    args = parser.parse_args()
    client = Client(args.base_url, args.model, args.delay)
    rows = list(read_jsonl(args.cache)) if args.cache.exists() else []
    seen = {row["parent_id"] for row in rows}
    for lang, site, language in (("en", "stackoverflow", "English"), ("ru", "ru.stackoverflow", "Russian")):
        found = sum(row["lang"] == lang and row["label"] == 0 for row in rows)
        if found >= args.per_lang:
            continue
        for item in initial_questions(site):
            group_id = stable_id(site, item["question_id"])
            if group_id in seen or item.get("last_edit_date", 0) >= 1640995200:
                continue
            pair = passages(item)
            if pair is None:
                continue
            prose, code = pair
            prompt = (
                f"Rewrite the prose of this {language} Stack Overflow question without changing "
                "its intent. Preserve the topic and similar length. Do not include code or "
                f"Markdown. The exact same code block will be attached later.\n<source>\n{prose}\n</source>"
            )
            generated = clean_text(client.generate(prompt, max_tokens=320, seed=SEED))
            if not 0.5 <= len(generated) / len(prose) <= 1.85:
                continue
            common = {
                "group_id": group_id, "parent_id": group_id, "lang": lang,
                "variant": "code_in_text", "domain": "technical_qa", "url": item["link"],
                "author": item.get("owner", {}).get("display_name", ""),
                "license": item.get("content_license", "CC BY-SA 4.0"),
            }
            for label, body in enumerate((prose, generated)):
                text = body + "\n\n" + "\x60" * 3 + "python\n" + code + "\n" + "\x60" * 3
                rows.append({
                    **common, "id": stable_id(group_id, label), "label": label, "text": text,
                    "length": len(text), "prompt": prompt if label else "",
                })
            found += 1
            seen.add(group_id)
            write_jsonl(args.cache, rows)
            print(f"{lang} code pairs {found}/{args.per_lang}", flush=True)
            if found >= args.per_lang:
                break
    if not rows:
        raise RuntimeError("No length-matched questions with code")
    with atomic_path(args.output) as temp:
        pd.DataFrame(rows).to_parquet(temp, index=False)


if __name__ == "__main__":
    main()
