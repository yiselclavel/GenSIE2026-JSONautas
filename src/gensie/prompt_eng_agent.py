import os
import json
from typing import Any, Dict
from openai import OpenAI
from gensie.agent import GenSIEAgent, Participant, ParticipantInfo, PipelineInfo
from gensie.task import Task

class PromptEngAgent(GenSIEAgent):
    def __init__(self):
        self.client = OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL"),
            api_key=os.getenv("OPENAI_API_KEY", "sk-dummy"),
        )
        self.prompt_template = self._load_template()

    def _load_template(self) -> str:
        try:
            with open('system_prompt.md', 'r', encoding='utf-8') as file:
                return file.read()
        except FileNotFoundError:
            return "Extrae la información de {context} usando el esquema {schema}. Devuelve solo JSON."

    def run(self, task: Task, model: str) -> Dict[str, Any]:
        # Minifying the schema string to save valuable tokens in the context window
        minified_schema = json.dumps(task.target_schema, ensure_ascii=False, separators=(',', ':'))
        
        full_system_instructions = self.prompt_template.replace(
            "{schema}", minified_schema
        ).replace(
            "{context}", task.get_input_prompt()
        )

        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": full_system_instructions},
                    {"role": "user", "content": "Por favor, extrae la información en formato JSON."}
                ],
                temperature=0.0,
                response_format={ "type": "json_schema",
                                 "json_schema": {
                                "name": "extraction",
                                "schema": task.target_schema,
                                 "strict": True,
                                },
                } 
            )
            return json.loads(response.choices[0].message.content)
        except json.JSONDecodeError:
            return {"error": "El modelo no devolvió un JSON válido."}
        except Exception as e:
            return {"error": f"Error: {str(e)}"}
        