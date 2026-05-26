from gensie.rag_domain_agent import RAGDomainAgent
from gensie.schemas.core import GenSIESchema
from gensie.task import Task
from pydantic import Field


class SampleSchema(GenSIESchema):
    name: str = Field(..., description="A simple name")


class FakeVectorStore:
    def format_context(self, query: str, domain: str, top_k: int = 2) -> str:
        return "chunk " * 400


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
