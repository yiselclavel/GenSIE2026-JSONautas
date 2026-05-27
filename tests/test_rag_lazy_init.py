from unittest.mock import patch

from gensie.rag_domain_chunking_agent import RAGDomainChunkingAgent


def test_rag_agent_init_is_lazy():
    with patch("gensie.rag_domain_chunking_agent.DomainVectorStore") as fake_vector_store:
        agent = RAGDomainChunkingAgent()

        assert agent.vector_store is None
        fake_vector_store.assert_not_called()
