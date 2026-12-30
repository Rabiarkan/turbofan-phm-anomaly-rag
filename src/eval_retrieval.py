"""Retrieval baseline on the hand-labelled handbook queries.

    python -m src.eval_retrieval    # -> results/retrieval_bm25.csv

A chunk is relevant when its page is one of the query's gold pages. Queries without gold pages
are left out of the means and listed.
"""

import pandas as pd

from src.config import QUERIES, RESULTS, RETRIEVAL_K
from src.docs import load
from src.retrieval import BM25
from src.sensors import query_text

METRICS = ["rr", *(f"recall@{k}" for k in RETRIEVAL_K)]


def recall_at(pages: list[str], gold: set[str], k: int) -> float:
    return len(gold & set(pages[:k])) / len(gold)


def reciprocal_rank(pages: list[str], gold: set[str]) -> float:
    return next((1 / r for r, p in enumerate(pages, 1) if p in gold), 0.0)


def load_queries() -> pd.DataFrame:
    q = pd.read_csv(QUERIES, keep_default_na=False)
    q["text"] = q["query"]
    sensor = q["kind"] == "sensor"  # these rows hold a sensor name, not a sentence
    q.loc[sensor, "text"] = q.loc[sensor, "query"].map(query_text)
    q["gold"] = q["pages"].str.split().map(set)
    return q


def run(index: BM25, queries: pd.DataFrame, variant: str) -> pd.DataFrame:
    rows = []
    for q in queries.itertuples():
        pages = [c.page for c, _ in index.search(q.text, max(RETRIEVAL_K))]
        row = {"id": q.id, "kind": q.kind, "variant": variant, "top5": " ".join(pages[:5])}
        if q.gold:
            row["rr"] = reciprocal_rank(pages, q.gold)
            row |= {f"recall@{k}": recall_at(pages, q.gold, k) for k in RETRIEVAL_K}
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    chunks, queries = load(), load_queries()
    res = pd.concat(
        [
            run(BM25(chunks), queries, "text"),
            run(BM25(chunks, with_section=True), queries, "section+text"),
        ]
    )
    res.to_csv(RESULTS / "retrieval_bm25.csv", index=False)

    scored = res.dropna(subset=["rr"]).groupby(["variant", "kind"])
    print(scored[METRICS].mean().round(3).assign(n=scored.size()))  # mean rr = MRR
    print("no gold pages:", queries.loc[queries.gold.map(len) == 0, "id"].tolist())
