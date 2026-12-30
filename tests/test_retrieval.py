from src.docs import Chunk
from src.eval_retrieval import recall_at, reciprocal_rank
from src.retrieval import BM25, tokenize

CHUNKS = [
    Chunk("1-1:0", "1-1", "Fuel Controls", "the fuel control meters fuel flow to the engine"),
    Chunk("1-2:0", "1-2", "Compressor Section", "dirt on the blades lowers compressor efficiency"),
    Chunk("1-3:0", "1-3", "Turbine Engine Cooling", "secondary air flows around the liner"),
]


def test_tokenize():
    assert tokenize("Wf/P3 ratio, N1 and N2.") == ["wf", "p3", "ratio", "n1", "and", "n2"]


def test_search_ranks_the_matching_chunk_first():
    assert BM25(CHUNKS).search("compressor efficiency", k=1)[0][0].id == "1-2:0"


def test_section_words_count_only_when_added():
    assert BM25(CHUNKS).search("cooling", k=1)[0][1] == 0
    assert BM25(CHUNKS, with_section=True).search("cooling", k=1)[0][0].id == "1-3:0"


def test_metrics():
    pages, gold = ["10-44", "10-45", "10-45", "8-2"], {"10-45", "8-2"}
    assert reciprocal_rank(pages, gold) == 0.5
    assert reciprocal_rank(["1-1"], gold) == 0
    assert [recall_at(pages, gold, k) for k in (1, 3, 4)] == [0, 0.5, 1]
