from collections import Counter
import math
import os
from pathlib import Path
import re
import string

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from common import SEED, clean_text, text_windows


WORD = re.compile(r"[^\W_]+", re.UNICODE)
MARKDOWN = re.compile(r"(?m)^\s*(?:#{1,6} |[-*+] |\d+[.)] |> |[~\x60]{3})")
SENTENCE = re.compile(r"[.!?…]+(?:\s|$)")
CYRILLIC = re.compile(r"[а-яё]", re.IGNORECASE)
LATIN = re.compile(r"[a-z]", re.IGNORECASE)
PUNCTUATION = set(string.punctuation + "—–«»…“”")
STYLE_SEQUENCES = ("—", "–", "«", "»", '"', "'", ":", ";", "!", "?", "...", "\n\n")


def vector_text(text):
    return " ".join(" ".join(part.split()) for part in text_windows(clean_text(text), 3800))


def confounds(text):
    text = clean_text(text)
    sample = text[:10000]
    return [
        math.log1p(len(text)),
        len(MARKDOWN.findall(sample)) / max(1, sample.count("\n") + 1),
        len(CYRILLIC.findall(sample)) / max(1, len(sample)),
        len(LATIN.findall(sample)) / max(1, len(sample)),
    ]


def moments(values):
    if not values:
        return (0.0, 0.0)
    return float(np.mean(values)), float(np.std(values))


def stylometry(text):
    snippet = "\n".join(text_windows(clean_text(text), 2800))
    size = max(len(snippet), 1)
    words = WORD.findall(snippet)
    lower = [word.casefold() for word in words]
    n = max(1, len(words))
    word_counts = Counter(lower)
    bigrams = Counter(zip(lower, lower[1:]))
    lines = [line for line in snippet.splitlines() if line.strip()]
    sentences = [part for part in SENTENCE.split(snippet) if part.strip()]
    return [
        sum(ch.isupper() for ch in snippet) / size,
        sum(ch.isdigit() for ch in snippet) / size,
        sum(ch.isspace() for ch in snippet) / size,
        sum(ch in PUNCTUATION for ch in snippet) / size,
        sum(ch == "\n" for ch in snippet) / size,
        sum(not (ch.isalnum() or ch.isspace()) for ch in snippet) / size,
        sum(len(word) > 8 for word in words) / n,
        len(set(lower[:120])) / max(1, min(n, 120)),
        sum(freq == 1 for freq in word_counts.values()) / n,
        max(word_counts.values(), default=0) / n,
        sum(freq - 1 for freq in bigrams.values()) / n,
        max(bigrams.values(), default=0) / n,
        n / size,
        len(sentences) / n,
        *moments([len(word) for word in words]),
        *moments([len(WORD.findall(sentence)) for sentence in sentences]),
        *moments([len(line) for line in lines]),
        *(snippet.count(seq) / size for seq in STYLE_SEQUENCES),
    ]


def web_features(text):
    bounded = "\n".join(text_windows(clean_text(text), 3600))
    size = max(1, len(bounded))
    nonempty = [line.strip() for line in bounded.splitlines() if line.strip()]
    words = WORD.findall(bounded)
    chars = Counter(bounded)
    sentence_sizes = [len(WORD.findall(sent)) for sent in SENTENCE.split(bounded) if sent.strip()]
    n_sentences = max(1, len(sentence_sizes))
    n_lines = max(1, len(nonempty))
    nav_words = {
        "cookie", "cookies", "login", "menu", "copyright", "subscribe", "contact",
        "право", "сайт", "меню", "войти", "подписаться", "реклама",
    }
    paragraph_sizes = [len(paragraph) for paragraph in bounded.split("\n\n") if paragraph.strip()]
    return [
        *stylometry(bounded), *confounds(text),
        len(set(nonempty)) / n_lines,
        sum(len(line) <= 25 for line in nonempty) / n_lines,
        sum(line.endswith((".", "!", "?")) for line in nonempty) / n_lines,
        sum(line.isupper() for line in nonempty) / n_lines,
        sum(num < 8 for num in sentence_sizes) / n_sentences,
        sum(num > 30 for num in sentence_sizes) / n_sentences,
        sum(word.casefold() in nav_words for word in words) / max(1, len(words)),
        len(re.findall(r"(?i)https?://|www\.|\w+@\w+\.|<[/a-z]", bounded)) / size,
        len(re.findall(r"\b(?:19|20)\d{2}\b", bounded)) / size,
        len(re.findall(r"\d{3,}", bounded)) / size,
        len(chars) / size,
        -sum((n / size) * math.log(n / size) for n in chars.values()),
        *moments(paragraph_sizes),
        *(bounded.count(char) / size for char in ("|", "•", "_", "*", "#", "[", "(", "/", "@", "%", "ё")),
    ]


def design(texts, method):
    if method == "tfidf":
        return [vector_text(text) for text in texts]
    features = {"confounds": confounds, "web": web_features}.get(method, stylometry)
    return np.asarray([features(text) for text in texts], dtype=np.float32)


def classifier(method):
    if method == "tfidf":
        return make_pipeline(
            TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                max_features=160_000, sublinear_tf=True, dtype=np.float32,
            ),
            LogisticRegression(C=4, solver="liblinear", max_iter=600, random_state=SEED),
        )
    if method in ("features", "web"):
        return HistGradientBoostingClassifier(
            learning_rate=0.10, max_iter=160, max_leaf_nodes=19, min_samples_leaf=18,
            l2_regularization=2.0, early_stopping=False, random_state=SEED,
        )
    return LogisticRegression(C=4 if method == "embedding" else 1, max_iter=1000, random_state=SEED)


def fit_classifier(method, matrix, labels, weights):
    estimator = classifier(method)
    fit_args = {"logisticregression__sample_weight" if method == "tfidf" else "sample_weight": weights}
    return estimator.fit(matrix, labels, **fit_args)


class Encoder:
    def __init__(self, folder, threads=2, batch_size=24):
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = Path(folder)
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        pad = self.tokenizer.token_to_id("<pad>")
        self.tokenizer.enable_padding(pad_id=0 if pad is None else pad, pad_token="<pad>")
        self.tokenizer.enable_truncation(max_length=160)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"])
        self.inputs = {item.name for item in self.session.get_inputs()}
        self.output = next((item.name for item in self.session.get_outputs() if item.name == "last_hidden_state"),
                           self.session.get_outputs()[0].name)
        self.batch_size = batch_size

    def _embed(self, texts):
        encodings = self.tokenizer.encode_batch(texts)
        masks = np.array([item.attention_mask for item in encodings], dtype=np.int64)
        tensor = {
            "input_ids": np.array([item.ids for item in encodings], dtype=np.int64),
            "attention_mask": masks,
            "token_type_ids": np.array([item.type_ids for item in encodings], dtype=np.int64),
        }
        states = self.session.run([self.output], {name: tensor[name] for name in self.inputs})[0]
        mask = masks[:, :, None]
        means = (states * mask).sum(axis=1) / np.maximum(1, mask.sum(axis=1))
        return means / np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12)

    def transform(self, texts):
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            expanded, counts = [], []
            for text in texts[start:start + self.batch_size]:
                windows = text_windows(clean_text(text), 900)
                expanded.extend("passage: " + part for part in windows)
                counts.append(len(windows))
            embeddings = self._embed(expanded)
            index = 0
            for count in counts:
                vector = embeddings[index:index + count].mean(axis=0)
                vectors.append(vector / max(np.linalg.norm(vector), 1e-12))
                index += count
        return np.asarray(vectors, dtype=np.float32)
