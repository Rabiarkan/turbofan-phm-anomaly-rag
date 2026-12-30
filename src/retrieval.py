"""BM25 search over the handbook chunks."""

import re

import numpy as np
from rank_bm25 import BM25Okapi

from src.docs import Chunk

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class BM25:
    def __init__(self, chunks: list[Chunk], with_section: bool = False):
        self.chunks = chunks
        docs = [f"{c.section} {c.text}" if with_section else c.text for c in chunks]
        self.index = BM25Okapi([tokenize(d) for d in docs])

    def search(self, query: str, k: int = 10) -> list[tuple[Chunk, float]]:
        scores = self.index.get_scores(tokenize(query))
        top = np.argsort(-scores, kind="stable")[:k]  # ties keep chunk order
        return [(self.chunks[i], float(scores[i])) for i in top]
