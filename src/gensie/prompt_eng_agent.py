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
            with open('system_prompt_v2.md', 'r', encoding='utf-8') as file:
                print("COMPLETO CAMAJAN")
                return file.read()
        except FileNotFoundError:
            return "Extrae la información de {context} usando el esquema {schema}. Devuelve solo JSON."

    def run(self, task: Task, model: str) -> Dict[str, Any]:
        schema_str = json.dumps(task.target_schema, ensure_ascii=False, indent=2)
        
        full_system_instructions = self.prompt_template.replace(
            "{schema}", schema_str
        ).replace(
            "{context}", task.get_input_prompt()
        )

        # Configuración común
        configuracion = {
            "temperature": 0.0,      # Determinista
            "top_p": 0.9,
            "max_tokens": 1024,      # Suficiente para JSON esperado
            "stop": ["```"], # Prevenir markdown residual
        }

        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": full_system_instructions},
                    {"role": "user", "content": "Extrae."}
                ],
                **configuracion,   # Expande temperature, top_p, max_tokens, stop
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "extraction_response",
                        "schema": task.target_schema,
                        "strict": True,
                    },
                }
            )
            
            content = response.choices[0].message.content.strip()
            # Limpieza opcional, aunque stop=["```"] ayuda a que no aparezcan
            if content.startswith("```json"):
                content = content[7:]
            if content.endswith("```"):
                content = content[:-3]
                
            return json.loads(content)
            
        except json.JSONDecodeError:
            return {"error": "El modelo no devolvió un JSON válido."}
        except Exception as e:
            return {"error": f"Error: {str(e)}"}