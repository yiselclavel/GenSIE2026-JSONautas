import numpy as np

from gensie.rag_domain_glove_agent import DomainGloveVectorStore


class DummyGloVeModel:
    def sentence_embedding(self, text: str) -> np.ndarray:
        return np.array([1.0, 0.0], dtype=np.float32)


def test_domain_glove_vector_store_search_returns_best_match():
    store = object.__new__(DomainGloveVectorStore)
    store.glove = DummyGloVeModel()
    store.stores = {
        "medical": {
            "documents": ["best match", "other doc"],
            "embeddings": [
                np.array([1.0, 0.0], dtype=np.float32),
                np.array([0.0, 1.0], dtype=np.float32),
            ],
            "embeddings_matrix": np.array(
                [[1.0, 0.0], [0.0, 1.0]], dtype=np.float32
            ),
            "metadata": [
                {"source": "a.txt", "subdomain": "drug_safety"},
                {"source": "b.txt", "subdomain": "other"},
            ],
        }
    }

    results = store.search("dummy query", "medical", top_k=1, threshold=0.0)

    assert len(results) == 1
    assert results[0]["content"] == "best match"
    assert results[0]["metadata"]["subdomain"] == "drug_safety"
    assert np.isclose(results[0]["score"], 1.0)


def test_domain_glove_vector_store_search_prefers_subdomain_then_domain():
    store = object.__new__(DomainGloveVectorStore)
    store.glove = DummyGloVeModel()
    store.stores = {
        "medical": {
            "documents": ["subdoc", "domain_doc"],
            "embeddings": [
                np.array([1.0, 0.0], dtype=np.float32),
                np.array([0.0, 1.0], dtype=np.float32),
            ],
            "embeddings_matrix": np.array(
                [[1.0, 0.0], [0.0, 1.0]], dtype=np.float32
            ),
            "metadata": [
                {"source": "sub.txt", "subdomain": "drug_safety"},
                {"source": "domain.txt", "subdomain": "other"},
            ],
        }
    }

    subdomain_results = store.search(
        "query", "medical", top_k=1, threshold=0.0, subdomain="drug_safety"
    )
    assert len(subdomain_results) == 1
    assert subdomain_results[0]["metadata"]["subdomain"] == "drug_safety"

    fallback_results = store.search(
        "query", "medical", top_k=1, threshold=0.0, subdomain="missing"
    )
    assert len(fallback_results) == 1
    assert fallback_results[0]["metadata"]["subdomain"] == "drug_safety"
