"""LangGraph workflow.

Current flow:  START -> query_rewrite -> retrieval -> END
Next step adds generation and verification, with a conditional edge that loops
back to query_rewrite when the answer is not grounded.
"""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from rag_pipeline.agents.query_rewrite import QueryRewriteAgent
from rag_pipeline.agents.retrieval import RetrievalAgent
from rag_pipeline.agents.state import RAGState
from rag_pipeline.config import Settings


def build_graph(rewrite: QueryRewriteAgent, retrieval: RetrievalAgent) -> CompiledStateGraph:
    graph = StateGraph(RAGState)
    graph.add_node("query_rewrite", rewrite)
    graph.add_node("retrieval", retrieval)

    graph.add_edge(START, "query_rewrite")
    graph.add_edge("query_rewrite", "retrieval")
    graph.add_edge("retrieval", END)
    return graph.compile()


def build_default_graph(settings: Settings) -> CompiledStateGraph:
    """Wire the graph with the real Azure clients."""
    # Imported here so tests that use fakes never need Azure settings.
    from rag_pipeline.core.llm import build_chat_model
    from rag_pipeline.ingestion.embedder import AzureOpenAIEmbedder
    from rag_pipeline.retrieval.azure_search import AzureSearchRetriever

    chat_model = build_chat_model(settings.azure_openai)
    rewrite = QueryRewriteAgent.from_chat_model(chat_model, settings.collections)
    retrieval = RetrievalAgent(
        retriever=AzureSearchRetriever(settings.azure_search),
        embedder=AzureOpenAIEmbedder(settings.azure_openai),
        top_k=settings.azure_search.top_k,
        max_parents=settings.pipeline.max_parent_docs,
    )
    return build_graph(rewrite, retrieval)
