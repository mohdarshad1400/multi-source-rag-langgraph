"""Fakes shared by agent tests."""

from rag_pipeline.agents.query_rewrite import RewriteOutput
from rag_pipeline.retrieval.models import ParentRecord, RetrievedDocument, SearchHit

COLLECTIONS = {
    "hr_policies": "Leave, benefits and expense policies",
    "finance_reports": "Quarterly and annual results",
    "product_docs": "Product manuals",
}


class FakeStructuredLLM:
    def __init__(self, output: RewriteOutput | None = None, error: Exception | None = None):
        self.output = output
        self.error = error
        self.calls: list[list] = []

    def invoke(self, messages):
        self.calls.append(messages)
        if self.error:
            raise self.error
        return self.output

    @property
    def last_system_prompt(self) -> str:
        return self.calls[-1][0].content


class SequenceLLM:
    """Returns the given outputs one per call; an Exception in the list is raised."""

    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.calls: list[list] = []

    def invoke(self, messages):
        self.calls.append(messages)
        output = self.outputs[min(len(self.calls), len(self.outputs)) - 1]
        if isinstance(output, Exception):
            raise output
        return output

    @property
    def last_system_prompt(self) -> str:
        return self.calls[-1][0].content

    @property
    def last_user_message(self) -> str:
        return self.calls[-1][1].content


class FakeEmbedder:
    def __init__(self) -> None:
        self.inputs: list[str] = []

    def embed(self, texts):
        self.inputs.extend(texts)
        return [[0.1, 0.2] for _ in texts]


def parent(pid: str, collection: str = "hr_policies") -> ParentRecord:
    return ParentRecord(
        id=pid,
        content=f"parent text {pid}",
        title="Employee Handbook",
        section="Leave Policy",
        page_number=3,
        collection=collection,
        source_path="data/hr/handbook.pdf",
    )


class FakeRetriever:
    def __init__(self, hits: list[SearchHit], parents: dict[str, ParentRecord]):
        self.hits = hits
        self.parents = parents
        self.search_calls: list[dict] = []
        self.parent_calls: list[list[str]] = []

    def search_children(self, query, vector, collections, top_k):
        self.search_calls.append({"query": query, "collections": collections, "top_k": top_k})
        return self.hits

    def get_parents(self, parent_ids):
        self.parent_calls.append(parent_ids)
        return {pid: self.parents[pid] for pid in parent_ids if pid in self.parents}


def document(pid: str, content: str, page: int = 3) -> RetrievedDocument:
    return RetrievedDocument(
        parent_id=pid,
        content=content,
        title="Employee Handbook",
        section="Leave Policy",
        page_number=page,
        collection="hr_policies",
        source_path="data/hr/handbook.pdf",
        relevance=3.0,
        matched_text=content,
    )
