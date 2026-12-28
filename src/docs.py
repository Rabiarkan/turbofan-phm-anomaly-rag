"""Chunk the FAA handbook chapters in docs/maintenance/ for retrieval.

    python -m src.docs    # -> data/processed/handbook_chunks.jsonl

Only the parts listed in HANDBOOK_CHAPTERS are read. Sections come from the table of contents,
pages keep the handbook label (10-45) so a citation points to a printed page.
"""

import json
import re
from dataclasses import asdict, dataclass
from itertools import pairwise

from pypdf import PdfReader

from src.config import (
    CHUNK_DROP_WORDS,
    CHUNK_MAX_WORDS,
    CHUNK_MIN_WORDS,
    CHUNKS,
    DOCS,
    HANDBOOK_CHAPTERS,
    HANDBOOK_TOC,
)

TOC_ROW = re.compile(r"^( *)(\S.*?)\s*\.{2,}\s*(\d{1,2})-(\d{1,2})\s*$")
CAPTION = re.compile(r"^Figure \d+-\d+\.")
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z•\[])")
SENTENCE_END = (".", "?", "!", "]", ":")


@dataclass
class Chunk:
    id: str
    page: str  # handbook page label, e.g. "10-45"
    section: str  # TOC path, e.g. "Turbine Engine Maintenance > Compressor Section"
    text: str


def read_toc(path) -> dict[tuple[int, int], list[tuple[str, str]]]:
    """(chapter, page) -> [(title, section path)], in reading order."""
    toc, stack = {}, []
    for page in PdfReader(path).pages:
        rows = [
            m.groups()
            for line in page.extract_text(extraction_mode="layout").splitlines()
            if (m := TOC_ROW.match(line))
        ]
        if not rows:
            continue
        base = min(len(r[0]) for r in rows)
        for indent, title, ch, pg in rows:
            level = min(2, round((len(indent) - base) / 6))  # levels sit 6-7 columns apart
            title = " ".join(title.split())  # the TOC has double spaces ("Turbine  Engines")
            stack[level:] = [title]
            toc.setdefault((int(ch), int(pg)), []).append((title, " > ".join(stack)))
    return toc


def is_noise(line: str) -> bool:
    s = line.strip()
    # figure labels and axis ticks have no lowercase letters
    return not s or (len(s) <= 40 and s.upper() == s) or CAPTION.match(s) is not None


def is_label(line: str) -> bool:
    if line.startswith("•"):  # short list items ("• Dent") are text
        return False
    # figure labels: short, no sentence punctuation (checked after headings are taken out)
    return len(line) < 30 and not line.endswith(SENTENCE_END + (",", ";"))


def page_lines(text: str, label: str) -> list[str]:
    lines = text.splitlines()
    if not lines or label not in (lines[0].strip(), lines[-1].strip()):
        raise ValueError(f"page label {label} not on the first or last line")
    return [s.strip() for s in lines if s.strip() != label and not is_noise(s)]


def split_sections(lines, headings, section):
    """Cut a page at its TOC headings -> [(section path, lines)]."""
    parts, rest = [(section, [])], ""
    for s in lines:
        if rest and rest.startswith(s):  # second line of a wrapped heading
            rest = rest[len(s) :].strip()
            continue
        hit = next(
            ((t, p) for t, p in headings if len(s) >= min(12, len(t)) and t.startswith(s)), None
        )
        if hit:
            parts.append((hit[1], []))
            rest = hit[0][len(s) :].strip()
            continue
        rest = ""
        if not is_label(s):
            parts[-1][1].append(s)
    return parts


def vocabulary(lines) -> set[str]:
    words = set()
    for s in lines:
        if s.endswith("-"):  # drop the word cut at the line end
            s = s.rsplit(" ", 1)[0] if " " in s else ""
        words.update(w.lower() for w in re.findall(r"[A-Za-z]+", s))
    return words


def join_lines(lines, vocab) -> str:
    text = ""
    for s in lines:
        cut = re.search(r"([A-Za-z]+)-$", text)
        if cut and s[:1].islower():
            word = cut[1] + re.match(r"[A-Za-z]+", s)[0]
            # deterio-ration -> deterioration, but keep high-pressure
            text = text[:-1] + s if word.lower() in vocab else text + s
        else:
            text = f"{text} {s}" if text else s
    return text


def pack(text: str, max_words: int = CHUNK_MAX_WORDS) -> list[str]:
    """Whole sentences, at most max_words per chunk (a longer sentence stays whole)."""
    chunks, buf, n = [], [], 0
    for sent in SENTENCE.split(text.strip()):
        w = len(sent.split())
        if buf and n + w > max_words:
            chunks.append(" ".join(buf))
            buf, n = [], 0
        if w:
            buf.append(sent)
            n += w
    return chunks + [" ".join(buf)] if buf else chunks


def mend_page_breaks(chunks: list[Chunk], vocab: set[str]) -> list[Chunk]:
    """Finish a sentence cut at a page end with the start of the next page. Only when the next
    page continues the same section; the chunk keeps the page where the sentence starts."""
    for a, b in pairwise(chunks):
        if a.page == b.page or a.section != b.section or a.text.rstrip().endswith(SENTENCE_END):
            continue
        head, *rest = SENTENCE.split(b.text, maxsplit=1)
        a.text = join_lines([a.text, head], vocab)
        b.text = rest[0] if rest else ""
    kept = [c for c in chunks if c.text]
    for c in kept:  # renumber ids per page after dropping emptied chunks
        c.id = f"{c.page}:{sum(k.page == c.page for k in kept[: kept.index(c)])}"
    return kept


def read_pages():
    for name, (ch, first, last, start, stop) in HANDBOOK_CHAPTERS.items():
        pdf = PdfReader(DOCS / name)
        if last > len(pdf.pages):
            raise ValueError(f"{name}: {len(pdf.pages)} pages, config wants {last}")
        for p in range(first, last + 1):
            label = f"{ch}-{p}"
            yield (
                ch,
                p,
                page_lines(pdf.pages[p - 1].extract_text(), label),
                start if p == first else None,
                stop if p == last else None,
            )


def build() -> list[Chunk]:
    missing = [f for f in (HANDBOOK_TOC, *HANDBOOK_CHAPTERS) if not (DOCS / f).exists()]
    if missing:
        raise FileNotFoundError(f"put the FAA-H-8083-32B PDFs in {DOCS}: missing {missing}")
    toc = read_toc(DOCS / HANDBOOK_TOC)
    pages = list(read_pages())
    vocab = vocabulary(s for _, _, lines, _, _ in pages for s in lines)

    chunks, section, found = [], None, set()
    for ch, p, lines, start, stop in pages:
        label = f"{ch}-{p}"
        keep = start is None
        parts = split_sections(lines, toc.get((ch, p), []), None if start else section)
        found.update(path for path, _ in parts[1:])
        for path, part in parts:
            title = path.rsplit(" > ", 1)[-1] if path else ""
            keep = keep or bool(start and title.startswith(start))
            if stop and title.startswith(stop):
                break
            if not keep:
                continue
            section = path
            for text in pack(join_lines(part, vocab)):
                prev = chunks[-1] if chunks else None
                if (
                    prev
                    and (prev.page, prev.section) == (label, path)
                    and len(text.split()) < CHUNK_MIN_WORDS
                ):
                    prev.text += " " + text  # fold a short tail into the previous chunk
                    continue
                n = sum(c.page == label for c in chunks)
                chunks.append(Chunk(f"{label}:{n}", label, path, text))
    # a heading missed on its page would put its text under the previous section
    missed = [
        f"{ch}-{p} {t}"
        for ch, p, *_ in pages
        for t, path in toc.get((ch, p), [])
        if path not in found
    ]
    if missed:
        raise ValueError(f"TOC headings not found on their page: {missed}")
    # figure labels (1-59, 1-61); dropped before mending so no sentence text is lost
    chunks = [c for c in chunks if len(c.text.split()) >= CHUNK_DROP_WORDS]
    return mend_page_breaks(chunks, vocab)


def save(chunks: list[Chunk]) -> None:
    CHUNKS.write_text("".join(json.dumps(asdict(c)) + "\n" for c in chunks))


def load() -> list[Chunk]:
    return [Chunk(**json.loads(s)) for s in CHUNKS.read_text().splitlines()]


if __name__ == "__main__":
    chunks = build()
    save(chunks)
    words = sorted(len(c.text.split()) for c in chunks)
    print(
        f"{len(chunks)} chunks, words min/median/max "
        f"{words[0]}/{words[len(words) // 2]}/{words[-1]} -> {CHUNKS.name}"
    )
