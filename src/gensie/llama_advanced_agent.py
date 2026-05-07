import os
import json
import copy
from typing import Any, Dict
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# Cargamos las variables de entorno para que esta clase sea robusta 
# incluso si se importa directamente sin pasar por cuba_gen_ia.py
env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

from gensie.agent import GenSIEAgent
from gensie.task import Task

class LlamaAdvancedAgent(GenSIEAgent):
    """
    Agente avanzado para Llama 3.2 1B utilizando la técnica de 
    Cadena de Pensamiento Pre-generada (CoT + JSON) mediante "Structured Outputs".
    
    Toma la configuración requerida por el API de inferencia de HuggingFace (u otro endpoint compatible):
    - OPENAI_BASE_URL: Endpoint de la API (ej. https://api-inference.huggingface.co/v1/)
    - OPENAI_API_KEY: Tu Access Token de HuggingFace (HF_TOKEN).
    """

    def __init__(self):
        # Configuramos el cliente OpenAI utilizando las variables solicitadas
        self.client = OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL"),
            api_key=os.getenv("OPENAI_API_KEY", "sk-dummy"),
        )

        # System prompt súper restrictivo anti-alucinaciones adaptado para Llama
        self.system_prompt = (
            "Eres un experto en extracción estructurada de información en español. "
            "Debes apegarte ESTRICTAMENTE al texto fuente proporcionado.\n"
            "REGLAS CRÍTICAS:\n"
            "1. Si la información solicitada en un campo del esquema NO se menciona explícitamente "
            "o no se puede inferir directamente del texto, DEBES retornar null.\n"
            "2. Bajo ningún concepto inventes información o uses bases de conocimiento externas. "
            "Las fechas, nombres o cantidades deben ser idénticos a los del texto.\n"
            "3. Los valores de los enumeradores (Enum) deben cumplir exactamente su formato original."
        )

    def run(self, task: Task, model: str) -> Dict[str, Any]:
        """
        Ejecuta la extracción inyectando el paso de razonamiento en el esquema.
        """
        prompt = task.get_input_prompt()

        # 1. Aplicamos la técnica CoT + JSON: inyectamos un campo dinámico de razonamiento
        # IMPORTANTE: Hacemos una copia profunda (deepcopy) para no mutar el esquema original en memoria
        schema_with_cot = copy.deepcopy(task.target_schema)
        
        # Nos aseguramos de que properties y required existan
        if "properties" not in schema_with_cot:
            schema_with_cot["properties"] = {}
        
        # Inyectamos nuestro campo trampa/útil para que Llama piense primero
        schema_with_cot["properties"]["_razonamiento"] = {
            "type": "string",
            "description": "PASO 1: Explica paso a paso qué campos del esquema SÍ están en el contexto fuente y cuáles NO, razonando tu respuesta exhaustivamente antes de extraer sus respectivos valores."
        }
        
        # Sugerimos que la evaluación piense siempre (lo marcamos como requerido)
        if "required" in schema_with_cot:
            # Ponemos el razonamiento primero en la lista si podemos, aunque los dict son desordenados
            schema_with_cot["required"].insert(0, "_razonamiento")
        else:
            schema_with_cot["required"] = ["_razonamiento"]

        # 2. Llamamos a Llama a través del API compatible de OpenAI (ej. API Inference Serverless de HuggingFace)
        try:
            response = self.client.chat.completions.create(
                model="meta-llama/Llama-3.2-1B-Instruct", # Para HuggingFace, esto podría ser "meta-llama/Llama-3.2-1B-Instruct" por defecto
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "llama_cot_extraction",
                        "schema": schema_with_cot,
                        "strict": True, 
                    },
                },
                temperature=0.1, # Temperatura baja para que sea más determinista y halucine menos
            )

            # 3. Parseamos la respuesta
            content = response.choices[0].message.content
            extracted_data = json.loads(content)
            
            # 4. Eliminamos la clave temporal "_razonamiento" para limpiar la respuesta 
            # de forma que empate perfectamente con la evaluación de F1 score original
            if "_razonamiento" in extracted_data:
                del extracted_data["_razonamiento"]
                
            return extracted_data

        except (json.JSONDecodeError, AttributeError, IndexError) as e:
            return {"error": f"Fallo al parsear la respuesta del modelo: {str(e)}"}
        except Exception as e:
            return {"error": f"Error de Inferencia: {str(e)}"}
