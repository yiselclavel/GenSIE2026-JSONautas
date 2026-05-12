import logging
import os
import json
from typing import List, Tuple, Dict, Any, Optional
from sklearn.metrics.pairwise import cosine_similarity
from gensie.baseline import OfficialParticipant
from openai import OpenAI
from gensie.agent import GenSIEAgent, Participant, ParticipantInfo, PipelineInfo
from gensie.task import Task  
from datetime import datetime                   


# Configurar logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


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
        """Genera embedding promedio para una oración con limpieza mejorada"""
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


def download_glove_embeddings():
    """Carga embeddings GloVe"""
    import zipfile
    logger.info("Descomprimiendo...")
    with zipfile.ZipFile("data/vocab/glove.6B.50d.zip", 'r') as zip_ref:    # url = "https://nlp.stanford.edu/data/glove.6B.zip"
        zip_ref.extractall("data/vocab/")
        logger.info("¡Descarga completada!")
    

class RAGAgent(GenSIEAgent):
    
    def __init__(self):
        self.client = OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL"),
            api_key=os.getenv("OPENAI_API_KEY", "sk-dummy"),            
        )

    

    def add_knowledge_base(self, documents: List[Dict[str, Any]]):
        """Añade documentos a la base de conocimiento"""
        self.document_store.add_documents(documents)


    def query(
        self,
        question: str,
        query_type: str = "extraction",
        #custom_schema: Optional[Dict] = None,
        top_k: int = 5
    ) -> Dict[str, Any]:
        """
        Realiza una consulta RAG completa con extracción JSON

        Args:
            question: Pregunta o consulta
            query_type: Tipo de consulta ('extraction', 'entities')
            custom_schema: Schema JSON personalizado para extracción
            top_k: Número de documentos a recuperar

        Returns:
            Dict con respuesta estructurada
        """
        # Recuperar documentos relevantes
        relevant_docs = self.document_store.search(question, top_k=top_k)

        if not relevant_docs:
            logger.warning("No se encontraron documentos relevantes")
            return {
                'question': question,
                'response': {'error': 'No relevant documents found'},
                'context_used': [],
                'query_type': query_type
            }

        # Construir contexto
        context_parts = []
        for doc in relevant_docs:
            source = doc['metadata'].get('source', 'unknown')
            similarity = doc['similarity_score']
            context_parts.append(
                f"[Source: {source}, Relevance: {similarity:.2f}]\n{doc['content']}\n"
            )

        context = "\n---\n".join(context_parts)


    def run(self, task: Task, model: str) -> Dict[str, Any]:
        """
        Executes the extraction using OpenAI's response_format for strict schema compliance.
        """
        print("rag agent iniciado..."),
        
        system_prompt = f"""<|system|>
            You are an expert information extraction system. Your task is to analyze the provided context and extract structured information in JSON format.

            CRITICAL RULES:
            1. ONLY use information explicitly present in the context
            2. If information is not available, use null instead of making assumptions
            3. Respond ONLY with valid JSON, no additional text or explanations
            </|system|>

            <|user|>
            CONTEXT TO ANALYZE:
            {context[:4000]}  # Limit context to avoid token limits

            QUERY/EXTRACTION TASK:
            {query}

            REQUIRED JSON SCHEMA:
            {schema_str if schema_str else 'Extract relevant information in JSON native file'}

            Remember: Respond ONLY with the JSON object, nothing else.
            </|user|>

            <|assistant|>
            ```json
            """

        # system_prompt = ""        
        with open('src/gensie/system_prompt_rag.md', 'r', encoding='utf-8') as file:
            system_prompt = file.read()
            print(system_prompt)        
        prompt = task.get_input_prompt()
        glove_file = 'data/vocab/glove.6B.50d.txt'
        if not os.path.exists(glove_file):
            logger.warning(f"No se encontró {glove_file}")
            download_glove_embeddings()
        self.glove = GloVeEmbeddings(glove_file)
        self.document_store = DocumentStore(self.glove)
        
        #############################################################
        # Seleccionar prompt
        # prompt = self.prompts.extraction_prompt(context, question)
    
        # Call OpenAI with the task's JSON schema
        response = self.client.chat.completions.create(
            timeout=120.0,
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,  # Para respuesta deterministas
            top_p=1.0, # Con temperature=0, top_p se ignora
            frequency_penalty=0.0,
            presence_penalty=0.0,
            repeat_penalty = 1.0,
            seed=42,
            reasoning_effort="medium",  # Optional parameter for RAG agents 
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "extraction",
                    "schema": task.target_schema,
                    "strict": True,
                },
            },
        )

        # Parse the structured JSON response
        try:
            content = response.choices[0].message.content
            return json.loads(content)
        except (json.JSONDecodeError, AttributeError, IndexError) as e:
            # Fallback for unexpected API errors
            return {"error": f"Failed to parse model response: {str(e)}"}



def app():
    '''Main entry point for testing the RAGAgent.'''
    participant = OfficialParticipant()
    info = participant.get_info()
    print(f"Team: {info.team_name}")
    print(f"Institution: {info.institution}")
    print("Pipelines:")
    for pipeline in info.pipelines:
        print(f"  - {pipeline.name}: {pipeline.description}")


if __name__ == "__main__":
    app()
