import os
import json
import copy
from typing import Any, Dict
from pathlib import Path
from dotenv import load_dotenv

try:
    import outlines
    _outlines_available = True
except ImportError:
    outlines = None
    _outlines_available = False

from openai import OpenAI

# Cargamos las variables de entorno para mayor robustez
env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

if not os.getenv("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = "sk-dummy"

from gensie.agent import GenSIEAgent
from gensie.task import Task

class GrammarCDPromptApproachAgent(GenSIEAgent):
    """
    Agente que combina la estrategia de Prompt Engineering (carga de plantilla externa y
    reemplazo de contexto/esquema) con el enfoque de Gramáticas/CD (uso de 'outlines' y CoT dinámico).
    """

    def __init__(self):
        if not _outlines_available:
            raise ImportError(
                "La librería 'outlines' no está instalada. "
                "Instálala con: pip install outlines"
            )

        self.openai_client = OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL"),
            api_key=os.getenv("OPENAI_API_KEY", "sk-dummy"),
        )

        self.model_name = os.getenv("MODEL", "meta-llama/Llama-3.2-1B-Instruct")
        self.temperature = float(os.getenv("GENERATION_TEMPERATURE", "0.0"))
        self.max_tokens = int(os.getenv("GENERATION_MAX_TOKENS", "2048"))
        self.top_p = float(os.getenv("TOP_P", "1.0"))
        self.frequency_penalty = float(os.getenv("FREQUENCY_PENALTY", "0.0"))
        self.presence_penalty = float(os.getenv("PRESENCE_PENALTY", "0.0"))
        self.repeat_penalty = float(os.getenv("REPEAT_PENALTY", "1.0"))
        self.seed = int(os.getenv("SEED", "42"))

        self.thinking =  os.getenv("REASONING_EFFORT", 'low')

        self.model = outlines.from_openai(self.openai_client, self.model_name)
        self.prompt_template = self._load_template()

    def _load_template(self) -> str:
        try:
            template_path = Path(__file__).parent / 'system_prompt_gcd.md'
            with open(template_path, 'r', encoding='utf-8') as file:
                return file.read()
        except FileNotFoundError:
            return "Extrae la información de {context} usando el esquema {schema}. Devuelve solo JSON."

    def run(self, task: Task, model: str) -> Dict[str, Any]:
        """
        Ejecuta la extracción inyectando el esquema modificado con razonamiento dentro
        del prompt de sistema mediante la plantilla, y utiliza outlines para guiado gramatical.
        """
        # ==========================================
        # 1. ESTRATEGIA GRAMMAR CD: CoT + JSON SCHEMA
        # ==========================================
        schema_with_cot = copy.deepcopy(task.target_schema)

        if "properties" not in schema_with_cot:
            schema_with_cot["properties"] = {}

        schema_with_cot["properties"]["_reasoning"] = {
            "type": "string",
            "description": (
                "PASO 1: Explica paso a paso qué campos del esquema SÍ están presentes en el "
                "contexto fuente y cuáles NO lo están, razonando exhaustivamente "
                "antes de extraer sus respectivos valores."
            ),
        }

        if "required" in schema_with_cot:
            if "_reasoning" not in schema_with_cot["required"]:
                schema_with_cot["required"].insert(0, "_reasoning")
        else:
            schema_with_cot["required"] = ["_reasoning"]

        # ==========================================
        # 2. ESTRATEGIA PROMPT ENG: Plantilla dinámica
        # ==========================================
        # Se genera el string del esquema inyectado con CoT
        schema_str = json.dumps(schema_with_cot, ensure_ascii=False, indent=2)
        
        # Sustituimos variables en la plantilla de system_prompt_v2.md
        full_system_instructions = self.prompt_template.replace(
            "{schema}", schema_str
        ).replace(
            "{context}", task.get_input_prompt()
        )

        raw_messages = [
            {"role": "system", "content": full_system_instructions},
            {"role": "user", "content": "Extrae."}
        ]
        
        messages = outlines.inputs.Chat(raw_messages)

        # ==========================================
        # 3. GENERACIÓN RESTRINGIDA CON OUTLINES
        # ==========================================
        try:
            schema_for_outlines = json.dumps(schema_with_cot)
            output_type = outlines.json_schema(schema_for_outlines)
            
            generation_params = {
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "top_p": self.top_p,
                "frequency_penalty": self.frequency_penalty,
                "presence_penalty": self.presence_penalty,
                "seed": self.seed,
                "extra_body": {
                    "repeat_penalty": self.repeat_penalty
                },
                #"think":  self.thinking 
                "reasoning_effort": "high" if self.thinking else "low", 
            }

            #print(f"model argumens : {generation_params}")

            response = self.model.generate(messages, output_type, **generation_params)

            # 4. Parseo
            if isinstance(response, str):
                extracted_data = json.loads(response)
            elif isinstance(response, dict):
                extracted_data = response
            elif hasattr(response, "model_dump"):
                extracted_data = response.model_dump()
            else:
                extracted_data = json.loads(str(response))

            # 5. Eliminamos la clave CoT antes de retornar
            extracted_data.pop("_reasoning", None)

            return extracted_data

        except (json.JSONDecodeError, AttributeError, IndexError, TypeError) as e:
            print(f"ERROR PARSING MODEL RESPONSE: {e}")
            print(f"RAW RESPONSE WAS: {repr(response)}")
            return {"error": f"Fallo al parsear la respuesta con outlines: {str(e)}"}
        except Exception as e:
            import traceback
            print(f"ERROR IN AGENT RUN: {e}")
            traceback.print_exc()
            return {"error": f"Error de Inferencia (Outlines/OpenAI): {str(e)}"}
