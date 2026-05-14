from datetime import datetime
from dotenv import load_dotenv
from gensie.task import Task
from gensie.agent import GenSIEAgent, Participant, ParticipantInfo, PipelineInfo
from openai import OpenAI
#from gensie.baseline import OfficialParticipant
from sklearn.metrics.pairwise import cosine_similarity
from scipy import spatial
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
import json
import os
import logging
import sys
print("🚀 rag_agent.py se está ejecutando", flush=True)
print(f"   Python: {sys.executable}", flush=True)
print(f"   Args: {sys.argv}", flush=True)


# Configurar logging
load_dotenv(override=True)
logger = logging.getLogger("gensie")
logger.setLevel(logging.DEBUG)

class GloVeEmbeddings:
    """Carga y maneja embeddings GloVe"""

    def __init__(self, glove_path: str = 'glove.6B.50d.txt'):
        self.glove_path = glove_path
        self.embeddings_dict = {}
        self.dimension = 50
        self.load_embeddings()

    def load_embeddings(self):
        """Carga los embeddings desde el archivo GloVe"""
        logger.info(f"Cargando embeddings desde {self.glove_path}...")

        if not os.path.exists(self.glove_path):
            raise FileNotFoundError(
                f"No se encontró el archivo {self.glove_path}")

        with open(self.glove_path, 'r', encoding='utf-8') as f:
            for line in f:
                values = line.split()
                word = values[0]
                vector = np.asarray(values[1:], dtype='float32')
                self.embeddings_dict[word] = vector

        logger.info(
            f"Cargados {len(self.embeddings_dict)} embeddings de dimensión {self.dimension}")

    def get_vector(self, word: str) -> Optional[np.ndarray]:
        """Obtiene el vector de una palabra"""
        return self.embeddings_dict.get(word.lower())

    def sentence_embedding(self, sentence: str) -> np.ndarray:
        """Genera embedding promedio para una oración"""
        import re

        # Limpiar y tokenizar
        sentence = sentence.lower()
        # Solo palabras, sin puntuación
        words = re.findall(r'\b\w+\b', sentence)

        word_vectors = []
        for word in words:
            vector = self.get_vector(word)
            if vector is not None:
                word_vectors.append(vector)

        if not word_vectors:
            return np.zeros(self.dimension)

        # Usar media ponderada (más peso a palabras menos frecuentes)
        return np.mean(word_vectors, axis=0)

    def find_similar_words(self, word: str, top_n: int = 10) -> List[Tuple[str, float]]:
        """Encuentra palabras similares usando similitud coseno"""
        target_vector = self.get_vector(word)
        if target_vector is None:
            return []

        similarities = []
        for w, vec in self.embeddings_dict.items():
            if w != word:
                sim = 1 - spatial.distance.cosine(target_vector, vec)
                similarities.append((w, sim))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_n]


class DocumentStore:
    """Almacena y recupera documentos para RAG con metadatos mejorados"""

    def __init__(self, glove_model: GloVeEmbeddings):
        self.glove = glove_model
        self.documents = []
        self.document_embeddings = []
        self.metadata = []

    def add_documents(self, documents: List[Dict[str, Any]]):
        """
        Añade documentos al almacén con metadatos

        Args:
            documents: Lista de dicts con 'content' y opcionalmente 'metadata', 'source', 'date', etc.
        """
        for doc in documents:
            if isinstance(doc, str):
                # Compatibilidad hacia atrás
                content = doc
                meta = {'source': 'unknown',
                        'added_date': datetime.now().isoformat()}
            else:
                content = doc.get('content', '')
                meta = {
                    'source': doc.get('source', 'unknown'),
                    'title': doc.get('title', ''),
                    'date': doc.get('date', datetime.now().isoformat()),
                    'category': doc.get('category', 'general'),
                    'relevance_score': doc.get('relevance_score', 0.5)
                }

            self.documents.append(content)
            embedding = self.glove.sentence_embedding(content)
            self.document_embeddings.append(embedding)
            self.metadata.append(meta)

        logger.info(f"Añadidos {len(documents)} documentos al almacén")

    def search(self, query: str, top_k: int = 5, threshold: float = 0.1) -> List[Dict[str, Any]]:
        """
        Busca documentos más similares a la query

        Args:
            query: Texto de consulta
            top_k: Número de resultados
            threshold: Umbral mínimo de similitud
        """
        query_embedding = self.glove.sentence_embedding(query)

        if not self.document_embeddings:
            return []

        # Calcular similitudes
        doc_embeddings = np.array(self.document_embeddings)
        similarities = cosine_similarity(
            query_embedding.reshape(1, -1),
            doc_embeddings
        )[0]

        # Obtener top_k resultados con scores
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            if similarities[idx] > threshold:
                results.append({
                    'content': self.documents[idx],
                    'similarity_score': float(similarities[idx]),
                    'metadata': self.metadata[idx],
                    'index': int(idx)
                })
        return results

    def get_context_for_prompt(self, query: str, top_k: int = 5) -> str:
        """
        Obtiene el contexto formateado para incluir en el prompt del LLM.

        Args:
            query: La consulta del usuario
            top_k: Número de documentos a recuperar

        Returns:
            String con el contexto formateado
        """
        relevant_docs = self.search(query, top_k=top_k)

        if not relevant_docs:
            logger.warning("No se encontraron documentos relevantes")
            return "No relevant documents found in the knowledge base."

        context_parts = []
        for i, doc in enumerate(relevant_docs, 1):
            source = doc['metadata'].get('source', 'unknown')
            similarity = doc['similarity_score']
            context_parts.append(
                f"[Document {i}] [Source: {source}] [Relevance: {similarity:.2f}]\n"
                f"{doc['content']}\n"
            )
        return "\n---\n".join(context_parts)


def download_glove_embeddings():
    """Carga embeddings GloVe"""
    import zipfile
    logger.info("Descomprimiendo...")
    # url = "https://nlp.stanford.edu/data/glove.6B.zip"
    with zipfile.ZipFile("data/vocab/glove.6B.50d.zip", 'r') as zip_ref:
        zip_ref.extractall("data/vocab/")
        logger.info("¡Descarga completada!")


class RAGAgent(GenSIEAgent):

    def __init__(self):
        self.client = OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:1234/v1"),
            api_key=os.getenv("OPENAI_API_KEY", "sk-dummy"),
            timeout=120.0
        )
        # Inicializar GloVe y DocumentStore UNA SOLA VEZ
        glove_file = 'data/vocab/glove.6B.50d.txt'
        if not os.path.exists(glove_file):
            logger.warning(f"No se encontró {glove_file}")
            download_glove_embeddings()

        self.glove = GloVeEmbeddings(glove_file)
        self.document_store = DocumentStore(self.glove)

        # Cargar system prompt desde archivo
        #self.system_prompt = ""
        prompt_path = 'src/gensie/system_prompt_rag.md'
        if os.path.exists(prompt_path):
            with open(prompt_path, 'r', encoding='utf-8') as file:
                self.system_prompt = file.read()
        print(self.system_prompt)
        logger.info(self.system_prompt)
        # ── Generation hyper-parameters ──────────────────────────────────────
        self.temperature = float(os.getenv("GENERATION_TEMPERATURE", "0.0"))
        self.max_tokens = int(os.getenv("GENERATION_MAX_TOKENS", "2048"))
        self.top_p = float(os.getenv("TOP_P", "1.0"))
        self.frequency_penalty = float(os.getenv("FREQUENCY_PENALTY", "0.0"))
        self.presence_penalty = float(os.getenv("PRESENCE_PENALTY", "0.0"))
        self.repeat_penalty = float(os.getenv("REPEAT_PENALTY", "1.0"))
        self.seed = int(os.getenv("SEED", "42"))
        self.reasoning_effort = os.getenv("REASONING_EFFORT", "")

        logger.info("RAGAgent inicializado correctamente")


    def add_knowledge_base(self, documents: List[Dict[str, Any]]):
        """Añade documentos a la base de conocimiento"""
        self.document_store.add_documents(documents)


    def build_prompt_with_context(
        self,
        user_prompt: str,
        top_k: int = 5
    ) -> str:
        """
        Construye el prompt final inyectando el contexto recuperado con GloVe.

        Args:
            user_prompt: La pregunta o tarea del usuario
            top_k: Número de documentos a recuperar

        Returns:
            Prompt completo con contexto para el LLM
        """
        # 1. Recuperar contexto relevante usando GloVe
        context = self.document_store.get_context_for_prompt(
            query=user_prompt,
            top_k=top_k
        )

        # 2. Construir el prompt completo
        full_prompt = f"""CONTEXT INFORMATION:
{context}

USER QUERY:
{user_prompt}

INSTRUCTIONS:
- Use ONLY the context provided above to answer the query
- If the context doesn't contain the answer, state that clearly
- Extract all relevant information in the specified JSON format
"""
        return full_prompt


    def run(self, task: Task, model: str) -> Dict[str, Any]:
        """
        Executes the extraction using OpenAI's response_format for strict schema compliance.
        """
        logger.info("RAG Agent iniciado...")
        
        # system_prompt = ""
        # with open('src/gensie/system_prompt_rag.md', 'r', encoding='utf-8') as file:
        #     system_prompt = file.read()
        prompt = task.get_input_prompt()
        # Construir prompt con contexto de GloVe
        enhanced_prompt = self.build_prompt_with_context(
            user_prompt=prompt,
            top_k=5
        )
        logger.info(prompt)
        logger.info(enhanced_prompt)
        # Construir los parámetros de generación
        completion_params = {
            "model": model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": enhanced_prompt},
            ],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
            "seed": self.seed,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "extraction",
                    "schema": task.target_schema,
                    "strict": True,
                },
            },
            "extra_body": {
                "repeat_penalty": self.repeat_penalty
            }
        }

        # Solo añadir reasoning_effort si el usuario lo configuró y no está vacío
        if self.reasoning_effort and self.reasoning_effort.lower() not in ["", "none", "null"]:
            completion_params["reasoning_effort"] = self.reasoning_effort

        # Call OpenAI with the task's JSON schema
        response = self.client.chat.completions.create(**completion_params)

        # Parse the structured JSON response
        try:
            content = response.choices[0].message.content
            return json.loads(content)
        except (json.JSONDecodeError, AttributeError, IndexError) as e:
            # Fallback for unexpected API errors
            return {"error": f"Failed to parse model response: {str(e)}"}


# def app():
#     '''Main entry point for testing the RAGAgent.'''
#     participant = OfficialParticipant()
#     info = participant.get_info()
#     print(f"Team: {info.team_name}")
#     print(f"Institution: {info.institution}")
#     print("Pipelines:")
#     for pipeline in info.pipelines:
#         print(f"  - {pipeline.name}: {pipeline.description}")


# if __name__ == "__main__":
#     app()
