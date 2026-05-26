from types import SimpleNamespace

from gensie.rag_domain_agent import DomainVectorStore, RAGDomainAgent
from gensie.schemas.core import GenSIESchema
from gensie.task import Task
from pydantic import Field


class SampleSchema(GenSIESchema):
    name: str = Field(..., description="A simple name")


class FakeVectorStore:
    def format_context(self, query: str, domain: str, top_k: int = 2) -> str:
        return "chunk " * 400


class DummyCompletions:
    def __init__(self):
        self.last_kwargs = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content='{"name": "A"}')
                )
            ]
        )


class DummyClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=DummyCompletions())


def test_request_messages_fit_in_reasonable_size():
    task = Task.create(
        text="A " * 800,
        schema_class=SampleSchema,
        task_id="test_001",
        instruction="Extrae el nombre del texto.",
    )
    agent = RAGDomainAgent()
    agent.vector_store = FakeVectorStore()

    system_prompt, user_prompt = agent._build_request_messages(task, "cultural")

    assert len(system_prompt) < 7000
    assert len(user_prompt) < 5000
    assert "{context}" not in system_prompt


def test_run_uses_configured_max_tokens(monkeypatch):
    monkeypatch.setenv("MAX_TOKENS", "123")

    task = Task.create(
        text="A " * 800,
        schema_class=SampleSchema,
        task_id="test_001",
        instruction="Extrae el nombre del texto.",
    )

    agent = object.__new__(RAGDomainAgent)
    agent.client = DummyClient()
    agent.vector_store = FakeVectorStore()
    agent.system_prompt = "system"
    agent.temperature = 0.0
    agent.top_p = 1.0
    agent.frequency_penalty = 0.0
    agent.presence_penalty = 0.0
    agent.seed = 42
    agent.max_tokens = 123
    agent._schema_cache = {}

    result = agent.run(task, model="test-model")

    assert result == {"name": "A"}
    assert agent.client.chat.completions.last_kwargs["max_tokens"] == 123
    assert agent.client.chat.completions.last_kwargs["response_format"]["type"] == "json_schema"


class DummyEmbeddingModel:
    def embed_query(self, query):
        return [1.0, 0.0]


def test_search_prefers_subdomain_then_falls_back_to_domain():
    store = object.__new__(DomainVectorStore)
    store.embedding_model = DummyEmbeddingModel()
    store.stores = {
        "medical": {
            "documents": ["subdoc", "domain_doc"],
            "embeddings": [[1.0, 0.0], [0.0, 1.0]],
            "metadata": [
                {"source": "sub.txt", "subdomain": "drug_safety"},
                {"source": "domain.txt", "subdomain": "other"},
            ],
        }
    }

    subdomain_results = store.search("query", "medical", top_k=1, threshold=0.0, subdomain="drug_safety")
    assert len(subdomain_results) == 1
    assert subdomain_results[0]["metadata"]["subdomain"] == "drug_safety"

    fallback_results = store.search("query", "medical", top_k=1, threshold=0.0, subdomain="missing")
    assert len(fallback_results) == 1
    assert fallback_results[0]["metadata"]["subdomain"] == "drug_safety"
