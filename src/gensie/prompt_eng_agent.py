import os
import json
from typing import Any, Dict
from openai import OpenAI
from gensie.agent import GenSIEAgent
from gensie.task import Task
import os
import json
from typing import Any, Dict
from openai import OpenAI
from gensie.agent import GenSIEAgent, Participant, ParticipantInfo, PipelineInfo
from gensie.task import Task

class PromptEngAgent(GenSIEAgent):
    def __init__(self):
        """
        Inicializa el cliente de OpenAI y carga la plantilla de instrucciones.
        Configurado para usar OPENAI_BASE_URL (útil para modelos locales).
        """
        self.client = OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL"),
            api_key=os.getenv("OPENAI_API_KEY", "sk-dummy"),
        )
        self.prompt_template = self._load_template()

    def _load_template(self) -> str:
        """
        Carga la plantilla del sistema desde un archivo Markdown externo.
        """
        try:
            with open('system_prompt_gcd.md', 'r', encoding='utf-8') as file:
                return file.read()
        except FileNotFoundError:
            # Fallback robusto si el archivo no existe
            return (
                "Eres un experto en extracción de datos. "
                "Extrae la información del texto ({context}) "
                "siguiendo estrictamente este esquema JSON: {schema}."
            )

    def run(self, task: Task, model: str) -> Dict[str, Any]:
        """
        Ejecuta la extracción enviando la instrucción de la tarea en el mensaje del usuario.
        """
        # Serialización limpia del esquema JSON
        schema_str = json.dumps(task.target_schema, ensure_ascii=False, indent=2)
        
        # Preparamos el mensaje del sistema reemplazando las etiquetas
        # Se usa task.input_text para evitar la duplicación del esquema que tiene get_input_prompt()
        full_system_instructions = self.prompt_template.replace(
            "{schema}", schema_str
        ).replace(
            "{context}", task.input_text
        )

        # Configuración de generación
        configuracion = {
            "temperature": 0.0,      # Maximiza la precisión y determinismo
            "top_p": 1.0,
            "max_tokens": 4096,      # Espacio suficiente para el JSON de salida
            "stop": ["```"],         # Corta la generación si intenta escribir markdown
        }

        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    # El sistema establece las reglas de negocio y provee el contexto
                    {"role": "system", "content": full_system_instructions},
                    # El usuario envía la orden específica de la tarea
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
            # Captura errores de red, API o lógica interna
            return {"error": f"Error en la ejecución del agente: {str(e)}"}