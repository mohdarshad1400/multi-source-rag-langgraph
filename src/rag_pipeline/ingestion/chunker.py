"""Parent-child chunking over Document Intelligence markdown.

Why parent-child: small chunks give precise vector matches, but they often lack the
context the LLM needs to answer well. So we index small "child" chunks for retrieval
and keep larger "parent" chunks that we pass to the LLM after a child matches.

How it splits:
1. Split the markdown into sections on headings (#, ##, ###), tracking page numbers
   from Document Intelligence's <!-- PageBreak --> markers.
2. Split each section into blocks (paragraphs). HTML tables stay as one block, so a
   table is never cut in half.
3. Pack blocks into parent chunks up to `parent_max_tokens`.
4. Pack each parent's blocks into child chunks up to `child_max_tokens`, carrying
   the last small block over as overlap so sentences at the edge are not lost.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache

from rag_pipeline.ingestion.models import Chunk, ChunkType, ParsedDocument

TokenCounter = Callable[[str], int]

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.*)$")
_PAGE_BREAK = "<!-- PageBreak -->"
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


@lru_cache
def tiktoken_counter(encoding: str = "o200k_base") -> TokenCounter:
    """Token counter matching the GPT-4o tokenizer. Loaded lazily and cached."""
    import tiktoken

    enc = tiktoken.get_encoding(encoding)
    return lambda text: len(enc.encode(text))


@dataclass
class _Section:
    heading_path: str
    page_number: int
    blocks: list[str] = field(default_factory=list)


class ParentChildChunker:
    def __init__(
        self,
        parent_max_tokens: int = 1200,
        child_max_tokens: int = 300,
        child_overlap_tokens: int = 50,
        token_counter: TokenCounter | None = None,
    ) -> None:
        if child_max_tokens >= parent_max_tokens:
            raise ValueError("child_max_tokens must be smaller than parent_max_tokens")
        self.parent_max = parent_max_tokens
        self.child_max = child_max_tokens
        self.overlap = child_overlap_tokens
        self._count = token_counter or tiktoken_counter()

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        parent_idx = 0
        for section in self._split_sections(doc.markdown):
            for parent_blocks in self._pack(section.blocks, self.parent_max, overlap=0):
                parent_id = f"{doc.doc_id}-p{parent_idx}"
                chunks.append(
                    self._make_chunk(doc, section, parent_id, ChunkType.PARENT, parent_blocks)
                )
                child_groups = self._pack(parent_blocks, self.child_max, overlap=self.overlap)
                for child_idx, child_blocks in enumerate(child_groups):
                    chunk = self._make_chunk(
                        doc, section, f"{parent_id}-c{child_idx}", ChunkType.CHILD, child_blocks
                    )
                    chunk.parent_id = parent_id
                    chunks.append(chunk)
                parent_idx += 1
        return chunks

    def _make_chunk(
        self,
        doc: ParsedDocument,
        section: _Section,
        chunk_id: str,
        chunk_type: ChunkType,
        blocks: list[str],
    ) -> Chunk:
        return Chunk(
            id=chunk_id,
            doc_id=doc.doc_id,
            chunk_type=chunk_type,
            content="\n\n".join(blocks),
            title=doc.title,
            section=section.heading_path,
            collection=doc.collection,
            source_path=doc.source_path,
            page_number=section.page_number,
        )

    def _split_sections(self, markdown: str) -> list[_Section]:
        sections: list[_Section] = []
        headings: list[str] = []
        page = 1
        current = _Section(heading_path="", page_number=page)
        buffer: list[str] = []

        def flush_buffer() -> None:
            current.blocks.extend(_split_blocks("\n".join(buffer)))
            buffer.clear()

        for line in markdown.splitlines():
            if _PAGE_BREAK in line:
                page += 1
                continue
            match = _HEADING_RE.match(line)
            if match:
                flush_buffer()
                if current.blocks:
                    sections.append(current)
                level, text = len(match.group(1)), match.group(2).strip()
                headings = headings[: level - 1] + [text]
                current = _Section(heading_path=" > ".join(headings), page_number=page)
                continue
            buffer.append(line)

        flush_buffer()
        if current.blocks:
            sections.append(current)
        return sections

    def _pack(self, blocks: list[str], max_tokens: int, overlap: int) -> list[list[str]]:
        """Greedily pack blocks into groups that fit in max_tokens."""
        groups: list[list[str]] = []
        current: list[str] = []
        current_tokens = 0

        for block in self._split_oversized(blocks, max_tokens):
            tokens = self._count(block)
            if current and current_tokens + tokens > max_tokens:
                groups.append(current)
                last = current[-1]
                last_tokens = self._count(last)
                if overlap and last_tokens <= overlap and last_tokens + tokens <= max_tokens:
                    current, current_tokens = [last], last_tokens
                else:
                    current, current_tokens = [], 0
            current.append(block)
            current_tokens += tokens

        if current:
            groups.append(current)
        return groups

    def _split_oversized(self, blocks: list[str], max_tokens: int) -> list[str]:
        """A single block bigger than max_tokens is split on sentences, then on words."""
        result: list[str] = []
        for block in blocks:
            if self._count(block) <= max_tokens:
                result.append(block)
                continue
            if block.startswith("<table>"):
                result.extend(self._split_table(block, max_tokens))
                continue
            pieces = re.split(r"(?<=[.!?])\s+", block)
            if len(pieces) == 1:
                pieces = block.split()
            result.extend(self._join_pieces(pieces, max_tokens))
        return result

    def _split_table(self, table: str, max_tokens: int) -> list[str]:
        """Split a large table on rows and repeat the header row in every piece.

        Each piece stays a valid table, and the LLM still knows what each column means.
        A single row that is bigger than max_tokens is kept whole rather than cut.
        """
        rows = re.findall(r"<tr>.*?</tr>", table, flags=re.DOTALL)
        if len(rows) < 2:
            return [table]
        header, body = rows[0], rows[1:]
        pieces: list[str] = []
        current: list[str] = []
        for row in body:
            candidate = self._wrap_table(header, [*current, row])
            if current and self._count(candidate) > max_tokens:
                pieces.append(self._wrap_table(header, current))
                current = [row]
            else:
                current.append(row)
        if current:
            pieces.append(self._wrap_table(header, current))
        return pieces

    @staticmethod
    def _wrap_table(header: str, rows: list[str]) -> str:
        return "<table>\n" + "\n".join([header, *rows]) + "\n</table>"

    def _join_pieces(self, pieces: list[str], max_tokens: int) -> list[str]:
        out: list[str] = []
        current = ""
        for piece in pieces:
            candidate = f"{current} {piece}".strip()
            if current and self._count(candidate) > max_tokens:
                out.append(current)
                current = piece
            else:
                current = candidate
        if current:
            out.append(current)
        return out


def _split_blocks(text: str) -> list[str]:
    """Split text into paragraphs, keeping each <table>...</table> as one block."""
    text = _HTML_COMMENT_RE.sub("", text)
    blocks: list[str] = []
    for part in re.split(r"(<table>.*?</table>)", text, flags=re.DOTALL):
        part = part.strip()
        if not part:
            continue
        if part.startswith("<table>"):
            blocks.append(part)
        else:
            blocks.extend(p.strip() for p in re.split(r"\n\s*\n", part) if p.strip())
    return blocks
