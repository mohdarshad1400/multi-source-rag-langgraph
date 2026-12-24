"""LangGraph workflow.

START -> query_rewrite -> retrieval -> generation -> verification
              ^                                          |
              |                    not grounded,         |
              +---- prepare_retry <-- retries left ------+
                                                         |
                                   grounded, or no       |
                                   retries left -------> finalize -> END
"""

from functools import partial

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from rag_pipeline.agents.control import finalize, prepare_retry, route_after_verification
from rag_pipeline.agents.generation import GenerationAgent
from rag_pipeline.agents.query_rewrite import QueryRewriteAgent
from rag_pipeline.agents.retrieval import RetrievalAgent
from rag_pipeline.agents.state import RAGState
from rag_pipeline.agents.verification import VerificationAgent
from rag_pipeline.config import Settings


def build_graph(
    rewrite: QueryRewriteAgent,
    retrieval: RetrievalAgent,
    generation: GenerationAgent,
    verification: VerificationAgent,
    max_retries: int = 2,
) -> CompiledStateGraph:
    graph = StateGraph(RAGState)
    graph.add_node("query_rewrite", rewrite)
    graph.add_node("retrieval", retrieval)
    graph.add_node("generation", generation)
    graph.add_node("verification", verification)
    graph.add_node("prepare_retry", prepare_retry)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "query_rewrite")
    graph.add_edge("query_rewrite", "retrieval")
    graph.add_edge("retrieval", "generation")
    graph.add_edge("generation", "verification")
    graph.add_conditional_edges(
        "verification",
        partial(route_after_verification, max_retries=max_retries),
        {"retry": "prepare_retry", "finalize": "finalize"},
    )
    graph.add_edge("prepare_retry", "query_rewrite")
    graph.add_edge("finalize", END)
    return graph.compile()


def build_default_graph(settings: Settings) -> CompiledStateGraph:
    """Wire the graph with the real Azure clients."""
    # Imported here so tests that use mocks never need Azure settings.
    from rag_pipeline.core.llm import build_chat_model
    from rag_pipeline.ingestion.embedder import AzureOpenAIEmbedder
    from rag_pipeline.retrieval.azure_search import AzureSearchRetriever

    chat_model = build_chat_model(settings.azure_openai)
    return build_graph(
        rewrite=QueryRewriteAgent.from_chat_model(chat_model, settings.collections),
        retrieval=RetrievalAgent(
            retriever=AzureSearchRetriever(settings.azure_search),
            embedder=AzureOpenAIEmbedder(settings.azure_openai),
            top_k=settings.azure_search.top_k,
            max_parents=settings.pipeline.max_parent_docs,
        ),
        generation=GenerationAgent.from_chat_model(chat_model),
        verification=VerificationAgent.from_chat_model(
            chat_model, min_confidence=settings.pipeline.min_confidence
        ),
        max_retries=settings.pipeline.max_retries,
    )
