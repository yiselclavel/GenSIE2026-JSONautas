import os
import json
from typing import Any, Dict
from openai import OpenAI
from gensie.agent import GenSIEAgent, Participant, ParticipantInfo, PipelineInfo
from gensie.task import Task
from gensie.qwen_advanced_agent import QwenAdvancedAgent
from gensie.llama_advanced_agent import LlamaAdvancedAgent
from gensie.grammar_cd_approach import GrammarCDApproachAgent
from gensie.ragagent import RAGAgent
from gensie.prompt_eng_agent import PromptEngAgent

from dotenv import load_dotenv
from logging import getLogger

load_dotenv(override=True)
logger = getLogger("gensie")


class BasicAgent(GenSIEAgent):
    """
    Reference implementation using OpenAI Structured Outputs.
    Configurable via environment variables:
    - OPENAI_BASE_URL: (Optional) Custom endpoint for local LLMs.
    - OPENAI_API_KEY: (Required) Your API key.
    """

    def __init__(self):
        base_url = os.getenv("OPENAI_BASE_URL")
        api_key = os.getenv("OPENAI_API_KEY", "sk-dummy")
        
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=300.0,
        )
        self.system_prompt = (
            "You are a helpful assistant that extracts information from text "
            "according to a given JSON schema. Return only the JSON object."
        )

    def run(self, task: Task, model: str) -> Dict[str, Any]:
        """
        Executes the extraction using OpenAI's response_format for strict schema compliance.
        """
        # Clean schema for the prompt (remove additionalProperties: False which can confuse some LLMs)
        clean_schema = task.target_schema.copy()
        if "additionalProperties" in clean_schema:
            del clean_schema["additionalProperties"]
            
        prompt = (
            f"Extract information from the following text:\n\n{task.input_text}\n\n"
            f"The target JSON schema is:\n{json.dumps(clean_schema, indent=2)}\n\n"
            "IMPORTANT: Return ONLY a valid JSON object. No preamble or explanation."
        )

        # Call OpenAI with the task's JSON schema
        try:
            kwargs = {
                "model": model,
                "messages": [
                    {"role": "system", "content": "You are a precise data extraction assistant that always outputs valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.1,
                "max_tokens": 4096,
            }
            # Remove response_format temporarily to see if it's the cause of 400
            # kwargs["response_format"] = {"type": "json_object"}
            
            print(f"DEBUG: Calling LLM with model={model}")
            response = self.client.chat.completions.create(**kwargs)

            # Parse the structured JSON response
            content = response.choices[0].message.content
            return json.loads(content)
        except (json.JSONDecodeError, AttributeError, IndexError) as e:
            # Fallback for unexpected API errors
            return {"error": f"Failed to parse model response: {str(e)}"}
        except Exception as e:
            logger.error(f"LLM Call Error: {str(e)}")
            return {"error": str(e)}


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
            "preng" : PromptEngAgent(),
            "qwen_advanced": QwenAdvancedAgent(),
            "llama_advanced": LlamaAdvancedAgent(),
            "grammar_cd": GrammarCDApproachAgent(),
            # "pipeline2": MyCustomAgent(arg1, arg2...),
            # "pipeline3": AnotherAgent(...),
        }

    def get_info(self) -> ParticipantInfo:
        return ParticipantInfo(
            team_name="JSONautas",
            institution="UHO-UO-UCI",
            pipelines=[
                PipelineInfo( # GenSIE baseline
                    name="baseline",
                    description="Standard OpenAI agent using structured outputs.",
                ),
                PipelineInfo(
                    name="llama_advanced",
                    description="Advanced agent for Llama 3.2 1B utilizing COT and JSON outputs.",
                ),
                PipelineInfo(
                    name="grammar_cd",
                    description="Advanced agent utilizing outlines and OpenAI with Grammar CD approach.",
                ),
                # Add descriptions for your other pipelines here:
<<<<<<< HEAD
                PipelineInfo(name="prompt_eng", description="Standard prompt-based extraction."),
                PipelineInfo(name="rag", description="RAG-based extraction.t"),                
                PipelineInfo(name="gcdecoding", description="Extraction based on Grammar-Constrained Decoding."),
            ]
=======
                PipelineInfo(name="rag", description="My advanced RAG agent"),
                PipelineInfo(name="preng", description="My Prompt Eng agent"),
                PipelineInfo(name="pipeline3", description="My advanced agent"),
            ],
>>>>>>> qwen3_14b_develop_evaluation
        )

    def get_agent(self, pipeline_name: str) -> GenSIEAgent:
        if pipeline_name not in self.pipelines:
            # Fallback to default if pipeline not found, or raise error
            return self.pipelines["baseline"]
        return self.pipelines[pipeline_name]
