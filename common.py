from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.parse import urlsplit, urlunsplit


SEED = 42


@contextmanager
def atomic_path(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temp = Path(handle.name)
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows):
    with atomic_path(path) as temp, temp.open("w", encoding="utf-8") as dest:
        for row in rows:
            dest.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_json(path, value):
    with atomic_path(path) as temp:
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def stable_id(*parts):
    joined = "\x1f".join(str(part) for part in parts)
    return hashlib.blake2b(joined.encode("utf-8", errors="replace"), digest_size=16).hexdigest()


def fingerprint(text):
    return stable_id(" ".join(text.casefold().split()))


def canonical_url(url):
    if not url:
        return ""
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower().removeprefix("www.")
    except ValueError:
        return ""
    if not host or parts.scheme not in ("http", "https"):
        return ""
    return urlunsplit(("https", host, parts.path.rstrip("/") or "/", "", ""))


def clean_text(text):
    return text.replace("\x00", "").encode("utf-8", "replace").decode("utf-8").strip()


def text_windows(text, size=1600):
    if len(text) <= size * 2:
        return [text]
    return [text[:size], text[-size:]]


def registrable_domain(extractor, url):
    name = extractor(canonical_url(url))
    return ".".join(part for part in (name.domain, name.suffix) if part)
