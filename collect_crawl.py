import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import random
import re
from urllib.request import Request, urlopen

from common import SEED, atomic_path, canonical_url, clean_text, fingerprint, stable_id, write_jsonl


INDEX = "https://index.commoncrawl.org/collinfo.json"
DATA = "https://data.commoncrawl.org/"
ENGLISH_WORDS = set("the and of to that in for is was with are on have this from as can you an by it not".split())
RUSSIAN_WORDS = set("и в на не что как из для по это с к о но от был была их они также можно при".split())
WORDS = re.compile(r"[a-zа-яёіїєґў]+", re.IGNORECASE)


def language(text):
    sample = text[:2500].lower()
    if re.search(r"[іїєґў]", sample):
        return None
    tokens = WORDS.findall(sample)
    if len(tokens) < 40:
        return None
    russian = sum(word in RUSSIAN_WORDS for word in tokens)
    english = sum(word in ENGLISH_WORDS for word in tokens)
    if russian >= 5 and russian > 3 * english and len(re.findall("[а-яё]", sample)) > 2 * len(re.findall("[a-z]", sample)):
        return "ru"
    if english >= 8 and english > 3 * russian and len(re.findall("[a-z]", sample)) > 3 * len(re.findall("[а-яё]", sample)):
        return "en"
    return None


def year_crawls(years):
    with urlopen(INDEX, timeout=20) as response:
        indexes = json.load(response)
    available = {entry["id"] for entry in indexes if re.fullmatch(r"CC-MAIN-\d{4}-\d{2}", entry["id"])}
    result = []
    for year in years:
        candidates = sorted(crawl for crawl in available if crawl[8:12] == str(year))
        if not candidates:
            raise ValueError(f"No Common Crawl snapshots for {year}")
        result.append(candidates[-1])
    return result


def wet_paths(crawl):
    with urlopen(DATA + f"crawl-data/{crawl}/wet.paths.gz", timeout=25) as response:
        listing = gzip.decompress(response.read()).decode("ascii").splitlines()
    prefix = f"crawl-data/{crawl}/segments/"
    return [path for path in listing if path.startswith(prefix) and path.endswith(".warc.wet.gz")]


def wet_records(path, limit, cache=None):
    local = cache / (stable_id(path) + ".gz") if cache is not None else None
    cached = local is not None and local.is_file()
    source = local.open("rb") if cached else urlopen(DATA + path, timeout=25)
    with source as response, gzip.GzipFile(fileobj=response) as stream:
        try:
            yield from read_records(stream, limit)
        except EOFError:
            if not cached:
                raise


def read_records(stream, limit):
    seen = 0
    while seen < limit:
        line = stream.readline()
        if not line:
            break
        if not line.startswith(b"WARC/"):
            continue
        headers = {}
        while (line := stream.readline()).strip():
            key, _, value = line.partition(b":")
            headers[key.lower()] = value.strip()
        size = int(headers.get(b"content-length", b"0"))
        if size < 0:
            raise ValueError("Negative WET Content-Length")
        payload = stream.read(min(size, 48_000))
        remaining = size - len(payload)
        while remaining > 0:
            discarded = stream.read(min(remaining, 65536))
            if not discarded:
                raise EOFError("Incomplete WET record")
            remaining -= len(discarded)
        if headers.get(b"warc-type") == b"conversion":
            seen += 1
            url = headers.get(b"warc-target-uri", b"").decode("utf-8", errors="replace")
            date = headers.get(b"warc-date", b"").decode("ascii", errors="replace")
            yield url, date, payload.decode("utf-8", errors="replace")


def collect(crawl, per_lang, files, records, seed, cache=None):
    rng = random.Random(stable_id(seed, crawl))
    paths = sorted(wet_paths(crawl))
    selected = rng.sample(paths, min(files + 2, len(paths)))
    buckets = {"en": [], "ru": []}
    counts = Counter()
    unique_urls = set()
    unique_texts = set()
    completed = 0
    for path in selected:
        if completed >= files:
            break
        try:
            for url, captured_at, text in wet_records(path, records, cache):
                normalized_url = canonical_url(url)
                if len(text) < 320 or not normalized_url or normalized_url in unique_urls:
                    continue
                lang = language(text)
                if not lang:
                    continue
                text = clean_text(text)
                if len(text) < 320:
                    continue
                signature = fingerprint(text)
                if signature in unique_texts:
                    continue
                unique_urls.add(normalized_url)
                unique_texts.add(signature)
                counts[lang] += 1
                rank = rng.randrange(counts[lang])
                bucket = buckets[lang]
                row = {
                    "id": stable_id(crawl, normalized_url),
                    "crawl": crawl,
                    "year": int(crawl[8:12]),
                    "captured_at": captured_at,
                    "url": url,
                    "lang": lang,
                    "wet_path": path,
                    "text": text,
                }
                if len(bucket) < per_lang:
                    bucket.append(row)
                elif rank < per_lang:
                    bucket[rank] = row
            completed += 1
            print(f"{crawl} WET files {completed}/{files}, eligible {dict(counts)}", flush=True)
        except (TimeoutError, OSError, ValueError) as exc:
            print(f"{crawl} WET read failed ({type(exc).__name__}), trying another file", flush=True)
    if completed < files:
        raise RuntimeError(f"{crawl}: scanned {completed} complete WET prefixes, expected {files}")
    for lang, bucket in buckets.items():
        if not bucket:
            raise RuntimeError(f"{crawl}: no eligible {lang} records")
    return sorted(buckets["en"] + buckets["ru"], key=lambda row: row["id"])


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--years", type=int, nargs="+")
    group.add_argument("--crawls", nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-lang", type=int, default=180)
    parser.add_argument("--files", type=int, default=3)
    parser.add_argument("--records", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--prefix-cache", type=Path)
    parser.add_argument("--prefix-bytes", type=int)
    args = parser.parse_args()
    crawls = args.crawls or year_crawls(args.years)
    args.output.mkdir(parents=True, exist_ok=True)
    for crawl in crawls:
        if not re.fullmatch(r"CC-MAIN-\d{4}-\d{2}", crawl):
            raise ValueError(f"Invalid crawl ID {crawl}")
        target = args.output / f"{crawl}.jsonl"
        if target.is_file():
            print(f"Already sampled {crawl}", flush=True)
            continue
        cache = args.prefix_cache
        if args.prefix_bytes:
            cache = cache or args.output / "prefix_cache"
            paths = sorted(wet_paths(crawl))
            rng = random.Random(stable_id(args.seed, crawl))
            selected = rng.sample(paths, min(args.files + 2, len(paths)))[:args.files]
            for path in selected:
                gz = cache / (stable_id(path) + ".gz")
                if gz.is_file() and gz.stat().st_size == args.prefix_bytes:
                    continue
                request = Request(DATA + path, headers={"Range": f"bytes=0-{args.prefix_bytes - 1}"})
                with urlopen(request, timeout=30) as response:
                    blob = response.read(args.prefix_bytes)
                if len(blob) != args.prefix_bytes:
                    raise OSError(f"Incomplete WET prefix for {crawl}")
                with atomic_path(gz) as temp:
                    temp.write_bytes(blob)
        rows = collect(crawl, args.per_lang, args.files, args.records, args.seed, cache)
        write_jsonl(target, rows)
        print(f"{crawl}: retained {dict(Counter(row['lang'] for row in rows))}", flush=True)


if __name__ == "__main__":
    main()
