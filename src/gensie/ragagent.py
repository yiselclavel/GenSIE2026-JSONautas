import os
import json
from typing import Any, Dict
from openai import OpenAI
from gensie.agent import GenSIEAgent, Participant, ParticipantInfo, PipelineInfo
from gensie.task import Task
from gensie.baseline import BasicAgent                          


class RAGAgent(GenSIEAgent):
    """
    Reference implementation using OpenAI Structured Outputs.
    Configurable via environment variables:
    - OPENAI_BASE_URL: (Optional) Custom endpoint for local LLMs.
    - OPENAI_API_KEY: (Required) Your API key.
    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
    """

    def __init__(self):
        self.client = OpenAI(
            base_url=os.getenv(OPENAI_BASE_URL),
            api_key=os.getenv(OPENAI_API_KEY, "sk-dummy"),
        )

    def run(self, task: Task, model: str) -> Dict[str, Any]:
        """
        Executes the extraction using OpenAI's response_format for strict schema compliance.
        """
        system_prompt = "You are a precise data extraction agent."
        prompt = task.get_input_prompt()

        # Call OpenAI with the task's JSON schema
        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,  # Ensure deterministic output for evaluation
            reasoning_effort="medium",  # Optional parameter for RAG agents 
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "extraction",
                    "schema": task.target_schema,
                    "strict": True,
                },
            },
        )

        # Parse the structured JSON response
        try:
            content = response.choices[0].message.content
            return json.loads(content)
        except (json.JSONDecodeError, AttributeError, IndexError) as e:
            # Fallback for unexpected API errors
            return {"error": f"Failed to parse model response: {str(e)}"}


class OfficialParticipant(Participant):
    """
    Standard entry point for the competition.
    Participants can configure up to 3 pipelines here.
    """

    def __init__(self):
        # Default pipeline using the reference BasicAgent
        self.pipelines = {
            "baseline": BasicAgent(),
            "rag": RAGAgent(),
           # "pipeline3": AnotherAgent(),
        }

    def get_info(self) -> ParticipantInfo:
        return ParticipantInfo(
            team_name="GenSIE Baseline Team",
            institution="Official",
            pipelines=[
                PipelineInfo(
                    name="baseline",
                    description="Standard OpenAI agent using structured outputs."
                ),
                # Add descriptions for your other pipelines here:
                PipelineInfo(name="rag", description="My advanced RAG agent"),
                PipelineInfo(name="pipeline3", description="My advanced RAG agent"),
            ]
        )

    def get_agent(self, pipeline_name: str) -> GenSIEAgent:
        if pipeline_name not in self.pipelines:
            # Fallback to default if pipeline not found, or raise error
            return self.pipelines["baseline"]
        return self.pipelines[pipeline_name]


def app():
    """Main entry point for testing the RAGAgent."""
    participant = OfficialParticipant()
    info = participant.get_info()
    print(f"Team: {info.team_name}")
    print(f"Institution: {info.institution}")
    print("Pipelines:")
    for pipeline in info.pipelines:
        print(f"  - {pipeline.name}: {pipeline.description}")


if __name__ == "__main__":
    app()
