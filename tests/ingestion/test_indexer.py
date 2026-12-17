from rag_pipeline.ingestion.indexer import SEMANTIC_CONFIG, build_index


def test_index_has_expected_fields():
    index = build_index("test-index", embedding_dimensions=3072)
    names = {f.name for f in index.fields}
    assert {"id", "doc_id", "parent_id", "chunk_type", "content", "content_vector"} <= names


def test_vector_field_uses_configured_dimensions():
    index = build_index("test-index", embedding_dimensions=1536)
    vector = next(f for f in index.fields if f.name == "content_vector")
    assert vector.vector_search_dimensions == 1536


def test_routing_and_filter_fields_are_filterable():
    index = build_index("test-index", embedding_dimensions=3072)
    fields = {f.name: f for f in index.fields}
    for name in ("collection", "doc_id", "parent_id", "chunk_type"):
        assert fields[name].filterable, name


def test_semantic_config_is_default():
    index = build_index("test-index", embedding_dimensions=3072)
    assert index.semantic_search.default_configuration_name == SEMANTIC_CONFIG
