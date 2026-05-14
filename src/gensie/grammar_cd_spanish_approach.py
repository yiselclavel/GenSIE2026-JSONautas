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

# Cargamos las variables de entorno para que esta clase sea robusta
# incluso si se importa directamente sin pasar por cuba_gen_ia.py
env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

# Configuramos variables de entorno por defecto para el cliente si no existen
if not os.getenv("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = "sk-dummy"

from gensie.agent import GenSIEAgent
from gensie.task import Task


class GrammarCDSpanishApproachAgent(GenSIEAgent):
    """
    Agente avanzado utilizando el enfoque de Gramáticas/CD mediante el módulo 'outlines'
    y su integración con modelos de OpenAI (o endpoints compatibles como HuggingFace).

    Toma la configuración requerida por el API de inferencia de HuggingFace (u otro endpoint compatible):
    - OPENAI_BASE_URL: Endpoint de la API (ej. https://api-inference.huggingface.co/v1/)
    - OPENAI_API_KEY: Tu Access Token de HuggingFace (HF_TOKEN).

    Nota: Requiere outlines >= 0.1 (API nueva: outlines.from_openai / outlines.json_schema).
          Este agente coloca todos los prompts en español.
    """

    def __init__(self):
        if not _outlines_available:
            raise ImportError(
                "La librería 'outlines' no está instalada. "
                "Instálala con: pip install outlines"
            )

        # Configuramos el cliente OpenAI explícitamente
        self.openai_client = OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL"),
            api_key=os.getenv("OPENAI_API_KEY", "sk-dummy"),
        )

        # Model name – read from env (set by cuba_gen_ia.py or .env)
        self.model_name = os.getenv("MODEL", "meta-llama/Llama-3.2-1B-Instruct")

        # ── Generation hyper-parameters ──────────────────────────────────────
        self.temperature = float(os.getenv("GENERATION_TEMPERATURE", "0.1"))
        self.max_tokens = int(os.getenv("GENERATION_MAX_TOKENS", "2048"))
        self.top_p = float(os.getenv("TOP_P", "1.0"))
        self.frequency_penalty = float(os.getenv("FREQUENCY_PENALTY", "0.0"))
        self.presence_penalty = float(os.getenv("PRESENCE_PENALTY", "0.0"))
        self.repeat_penalty = float(os.getenv("REPEAT_PENALTY", "1.0"))
        self.seed = int(os.getenv("SEED", "42"))

        # Build the outlines model (>= 0.1 API)
        self.model = outlines.from_openai(self.openai_client, self.model_name)

        # System prompt súper restrictivo anti-alucinaciones adaptado para Llama
        self.system_prompt = (
            "Eres un experto en extracción de información estructurada en español. "
            "DEBES adherirte ESTRICTAMENTE al texto fuente proporcionado.\n"
            "REGLAS CRÍTICAS:\n"
            "1. Si la información solicitada para un campo del esquema NO se menciona explícitamente "
            "o no se puede inferir directamente del texto, DEBES retornar null.\n"
            "2. Bajo ninguna circunstancia inventes información o utilices bases de conocimiento externas. "
            "Las fechas, nombres o cantidades deben ser idénticos a los del texto.\n"
            "3. Los valores de los enumerados (Enum) deben coincidir exactamente con su formato original."
        )

    def run(self, task: Task, model: str) -> Dict[str, Any]:
        """
        Ejecuta la extracción inyectando el paso de razonamiento en el esquema
        y utiliza outlines para guiar la generación según el esquema JSON.
        """
        prompt = task.get_input_prompt()

        # 1. Aplicamos la técnica CoT + JSON: inyectamos un campo dinámico de razonamiento
        # IMPORTANTE: Hacemos una copia profunda (deepcopy) para no mutar el esquema original en memoria
        schema_with_cot = copy.deepcopy(task.target_schema)

        # Nos aseguramos de que properties y required existan
        if "properties" not in schema_with_cot:
            schema_with_cot["properties"] = {}

        # Inyectamos nuestro campo útil para que el modelo piense primero
        schema_with_cot["properties"]["_reasoning"] = {
            "type": "string",
            "description": (
                "PASO 1: Explica paso a paso qué campos del esquema SÍ están presentes en el "
                "contexto fuente y cuáles NO lo están, razonando exhaustivamente "
                "antes de extraer sus respectivos valores."
            ),
        }

        # Marcamos el razonamiento como requerido (primero en la lista)
        if "required" in schema_with_cot:
            if "_reasoning" not in schema_with_cot["required"]:
                schema_with_cot["required"].insert(0, "_reasoning")
        else:
            schema_with_cot["required"] = ["_reasoning"]

        # 2. Build the prompt as a structured messages list (OpenAI chat format).
        raw_messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]
        
        # In outlines >= 0.1, passing a raw list is interpreted as a list of images.
        # We must use outlines.inputs.Chat to pass chat messages.
        messages = outlines.inputs.Chat(raw_messages)

        # 3. Call outlines to generate forcing the expected JSON format
        try:
            schema_str = json.dumps(schema_with_cot)
            output_type = outlines.json_schema(schema_str)
            generation_params = {
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "top_p": self.top_p,
                "frequency_penalty": self.frequency_penalty,
                "presence_penalty": self.presence_penalty,
                "seed": self.seed,
                "extra_body": {
                    "repeat_penalty": self.repeat_penalty
                }
            }
            response = self.model.generate(messages, output_type, **generation_params)

            # 4. Parseamos la respuesta
            if isinstance(response, str):
                extracted_data = json.loads(response)
            elif isinstance(response, dict):
                extracted_data = response
            elif hasattr(response, "model_dump"):
                extracted_data = response.model_dump()
            else:
                extracted_data = json.loads(str(response))

            # 5. Eliminamos la clave temporal "_reasoning" para que la respuesta
            #    coincida exactamente con el esquema esperado por la evaluación F1
            extracted_data.pop("_reasoning", None)

            return extracted_data

        except (json.JSONDecodeError, AttributeError, IndexError, TypeError) as e:
            err_msg = f"Fallo al parsear la respuesta del modelo con outlines: {str(e)}"
            print(f"❌ [ERROR] {err_msg}")
            with open("last_error.txt", "w", encoding="utf-8") as f: f.write(err_msg)
            return {"error": err_msg}
        except Exception as e:
            err_msg = f"Error de Inferencia (Outlines/OpenAI): {str(e)}"
            import traceback
            tb = traceback.format_exc()
            print(f"❌ [ERROR] {err_msg}\n{tb}")
            with open("last_error.txt", "w", encoding="utf-8") as f: f.write(f"{err_msg}\n{tb}")
            return {"error": err_msg}
