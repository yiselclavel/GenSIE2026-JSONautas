import os
import json
from typing import Any, Dict
from openai import OpenAI
from gensie.agent import GenSIEAgent, Participant, ParticipantInfo, PipelineInfo
from gensie.task import Task
import logging
import sys
from dotenv import load_dotenv

# print(" prompt_eng_agent.py se está ejecutando", flush=True)
# print(f"  Python: {sys.executable}", flush=True)
# print(f"  Args: {sys.argv}", flush=True)

# Configurar logging
load_dotenv(override=False)
logger = logging.getLogger("gensie")
# logger.setLevel(logging.INFO)


class PromptEngAgent(GenSIEAgent):
    def __init__(self):
        """
        Inicializa el cliente de OpenAI, carga la plantilla de instrucciones
        y los hiperparámetros desde variables de entorno.
        """
        self.client = OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL"),
            api_key=os.getenv("OPENAI_API_KEY", "sk-dummy"),
        )
        self.prompt_template = self._load_template()

        # ── Generation hyper-parameters ──────────────────────────────────────
        self.temperature = float(os.getenv("TEMPERATURE", "0.0"))
        # self.max_tokens = int(os.getenv("MAX_TOKENS", "4096"))   # se mantiene fijo por ahora
        self.top_p = float(os.getenv("TOP_P", "1.0"))
        self.frequency_penalty = float(os.getenv("FREQUENCY_PENALTY", "0.0"))
        self.presence_penalty = float(os.getenv("PRESENCE_PENALTY", "0.0"))
        self.seed = int(os.getenv("SEED", "42"))

    def _load_template(self) -> str:
        """
        Carga la plantilla del sistema desde un archivo Markdown externo.
        """
        try:
            with open('src/gensie/system_prompt_gcd.md', 'r', encoding='utf-8') as file:
                return file.read()
        except FileNotFoundError:
            # Fallback robusto si el archivo no existe
            return (
                "Eres un experto en extracción de información estructurada en español. "
                "Tu única tarea es convertir el TEXTO proporcionado en un objeto JSON "
                "que siga exactamente el ESQUEMA adjunto.\n\n"
                "REGLAS CRÍTICAS DE EXTRACCIÓN:\n\n"
                "Adherencia Total: Basa tu respuesta exclusivamente en el texto fuente. "
                "No utilices bases de conocimiento externas ni inventes datos. "
                "Las fechas, nombres y cantidades deben ser idénticas a las del texto.\n\n"
                "Tratamiento de Nulos: Si la información para un campo NO se menciona "
                "explícitamente o no se puede inferir directamente, DEBES retornar null "
                "(sin comillas).\n\n"
                "Validación de Enums: Los valores de campos tipo \"Enum\" deben coincidir "
                "exactamente con el formato definido en el esquema.\n\n"
                "Formato de Salida: Responde ÚNICAMENTE con el objeto JSON. Sin explicaciones, "
                "sin markdown (no uses ```json), sin saludos ni texto adicional. "
                "El primer carácter debe ser \"{\" y el último \"}\".\n\n"
                "Serialización: Escapa comillas internas con \\ y no incluyas comas al final "
                "del último elemento.\n\n"
                "ESQUEMA:\n{schema}\n\n"
                "TEXTO A PROCESAR:\n{context}\n\n"
                "RECORDATORIO FINAL: Solo JSON. Si no está en el texto, el valor es null."
            )

    def run(self, task: Task, model: str) -> Dict[str, Any]:
        """
        Ejecuta la extracción enviando la instrucción de la tarea en el mensaje del usuario.
        """
        # Serialización limpia del esquema JSON
        schema_str = json.dumps(task.target_schema, ensure_ascii=False, indent=2)
        
        # Preparamos el mensaje del sistema reemplazando las etiquetas
        full_system_instructions = self.prompt_template.replace(
            "{schema}", schema_str
        ).replace(
            "{context}", task.input_text
        )

        # Configuración de generación usando los hiperparámetros cargados del entorno
        configuracion = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
            "seed": self.seed,
            "max_tokens": 8192,      # Espacio suficiente para el JSON de salida
            "stop": ["```"],         # Corta la generación si intenta escribir markdown
        }

        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": full_system_instructions},
                    {"role": "user", "content": task.instruction}
                ],
                **configuracion,
                # Forzamos la salida estructurada según el esquema de la tarea
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "extraction_response",
                        "schema": task.target_schema,
                        "strict": True,
                    },
                }
            )
            
            # Obtención y limpieza del contenido
            content = response.choices[0].message.content.strip()
            
            # Limpieza de seguridad en caso de que el modelo use bloques de código
            if content.startswith("```json"):
                content = content[7:]
            if content.endswith("```"):
                content = content[:-3]
                
            return json.loads(content)
            
        except json.JSONDecodeError:
            return {"error": "El modelo no devolvió un JSON válido."}
        except Exception as e:
            return {"error": f"Error en la ejecución del agente: {str(e)}"}