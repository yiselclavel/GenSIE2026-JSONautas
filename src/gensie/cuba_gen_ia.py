from gensie.grammar_cd_english_approach import GrammarCDEnglishApproachAgent
from gensie.grammar_cd_english_no_cot_approach import GrammarCDEnglishNoCoTApproachAgent
from gensie.grammar_cd_spanish_approach import GrammarCDSpanishApproachAgent
from gensie.grammar_cd_spanish_no_cot_approach import GrammarCDSpanishNoCoTApproachAgent
import os
from pathlib import Path
from dotenv import load_dotenv

# Cargamos las variables de entorno desde el archivo .env usando la librería estándar python-dotenv
# Esto garantiza que las variables se carguen en os.environ si no están definidas a nivel de SO.
env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

from gensie.agent import Participant, ParticipantInfo, PipelineInfo, GenSIEAgent
from gensie.baseline import BasicAgent
# Importamos la clase que creamos en el paso anterior
from gensie.qwen_advanced_agent import QwenAdvancedAgent
from gensie.llama_advanced_agent import LlamaAdvancedAgent
from gensie.grammar_cd_approach import GrammarCDApproachAgent

class CubaGenIAParticipant(Participant):
    """
    Punto de entrada oficial para el equipo CubaGenIA.
    Aquí registramos los pipelines que competirán en GenSIE.
    """

    def __init__(self):
        # Registramos nuestros agentes instanciados
        self.pipelines = {
            "baseline": BasicAgent(),
            "qwen_advanced": QwenAdvancedAgent(),
            "llama_advanced": LlamaAdvancedAgent(),
            "grammar_cd": GrammarCDApproachAgent(),
            "grammar_cd_english": GrammarCDEnglishApproachAgent(),
            "grammar_cd_english_no_cot": GrammarCDEnglishNoCoTApproachAgent(),
            "grammar_cd_spanish": GrammarCDSpanishApproachAgent(),
            "grammar_cd_spanish_no_cot": GrammarCDSpanishNoCoTApproachAgent(),
        }

    def get_info(self) -> ParticipantInfo:
        return ParticipantInfo(
            team_name="CubaGenIA",
            institution="Universidad de Holguin y Universidad de Oriente",  # Cámbialo por el nombre real de tu institución
            pipelines=[
                PipelineInfo(
                    name="baseline",
                    description="Agente estándar de OpenAI usando Structured Outputs como referencia."
                ),
                PipelineInfo(
                    name="qwen_advanced",
                    description="Agente avanzado basado en Qwen 3 14B con estrategia de Chain of Thought (Pre-generada) y penalización de alucinaciones."
                ),
                PipelineInfo(
                    name="llama_advanced",
                    description="Agente avanzado basado en Llama 3.2 1B usando la API compatible con OpenAI para extracción estructurada."
                ),
                PipelineInfo(
                    name="grammar_cd",
                    description="Agente avanzado utilizando outlines y OpenAI con enfoque de Gramáticas CD."
                ),
                   PipelineInfo(
                    name="grammar_cd_english",
                    description="Agente avanzado utilizando outlines y OpenAI con enfoque de Gramáticas CD y prompts en Inglés."
                ),
                PipelineInfo(
                    name="grammar_cd_english_no_cot",
                    description="Agente avanzado utilizando outlines y OpenAI con enfoque de Gramáticas CD y prompts en Inglés (Sin CoT)."
                ),
                PipelineInfo(
                    name="grammar_cd_spanish",
                    description="Agente avanzado utilizando outlines y OpenAI con enfoque de Gramáticas CD y prompts en Español."
                ),
                PipelineInfo(
                    name="grammar_cd_spanish_no_cot",
                    description="Agente avanzado utilizando outlines y OpenAI con enfoque de Gramáticas CD y prompts en Español (Sin CoT)."
                ),
            ]
        )

    def get_agent(self, pipeline_name: str) -> GenSIEAgent:
        # Si piden un pipeline que no tenemos, podemos devolver un error o un fallback
        if pipeline_name not in self.pipelines:
            raise ValueError(f"El pipeline '{pipeline_name}' no está registrado en CubaGenIAParticipant.")
        return self.pipelines[pipeline_name]
