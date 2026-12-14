from pydantic import BaseModel


class SearchHit(BaseModel):
    """A matching child chunk returned by hybrid search."""

    id: str
    parent_id: str
    content: str
    score: float
    reranker_score: float | None = None

    @property
    def relevance(self) -> float:
        # The semantic reranker score (0-4) is a better relevance signal than the
        # raw hybrid score, so prefer it when the semantic ranker ran.
        return self.reranker_score if self.reranker_score is not None else self.score


class ParentRecord(BaseModel):
    id: str
    content: str
    title: str
    section: str = ""
    page_number: int = 1
    collection: str
    source_path: str


class RetrievedDocument(BaseModel):
    """What the retrieval agent hands to the generation agent."""

    parent_id: str
    content: str
    title: str
    section: str
    page_number: int
    collection: str
    source_path: str
    relevance: float
    matched_text: str

    @property
    def citation(self) -> str:
        return f"{self.title}, p.{self.page_number}"

    def to_source(self) -> "SourceRef":
        return SourceRef(
            title=self.title,
            section=self.section,
            page_number=self.page_number,
            source_path=self.source_path,
        )


class SourceRef(BaseModel):
    """A source shown to the user next to the answer."""

    title: str
    section: str
    page_number: int
    source_path: str
