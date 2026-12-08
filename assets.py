import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from common import atomic_path, write_json


REPOSITORY = "Xenova/multilingual-e5-small"
REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
ENCODER_FILES = {"tokenizer.json": "tokenizer.json", "onnx/model_quantized.onnx": "model.onnx"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while data := handle.read(1024 * 1024):
            digest.update(data)
    return digest.hexdigest()


def fetch_encoder(directory):
    directory = Path(directory)
    manifest = directory / "manifest.json"
    if manifest.exists():
        expected = json.loads(manifest.read_text(encoding="utf-8"))
        if expected.get("revision") == REVISION:
            if all(
                (directory / name).is_file()
                and sha256(directory / name) == digest
                for name, digest in expected["sha256"].items()
            ):
                return
    checksums = {}
    for remote, local in ENCODER_FILES.items():
        url = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{remote}"
        print(f"Downloading {remote}", flush=True)
        digest = hashlib.sha256()
        with urlopen(url, timeout=45) as response, atomic_path(directory / local) as temp, temp.open("wb") as out:
            size = 0
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
                digest.update(chunk)
                size += len(chunk)
            expected_size = response.headers.get("Content-Length")
            if expected_size and size != int(expected_size):
                raise OSError(f"Incomplete download of {remote}")
            if size < 10_000:
                raise OSError(f"Unexpectedly small download of {remote}")
        checksums[local] = digest.hexdigest()
        print(f"Downloaded {local} ({size:,} bytes)", flush=True)
    write_json(manifest, {"repository": REPOSITORY, "revision": REVISION, "sha256": checksums})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/encoder")
    fetch_encoder(parser.parse_args().output)
