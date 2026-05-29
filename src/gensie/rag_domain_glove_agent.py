# rag_domain_glove_agent.py

import time
from datetime import datetime
from dotenv import load_dotenv
from gensie.agent import GenSIEAgent
from gensie.task import Task
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity
from scipy import spatial
import numpy as np
from typing import List, Dict, Any, Optional
import json
import os
import logging
from pathlib import Path

load_dotenv(override=True)
logger = logging.getLogger("gensie")


class GloVeEmbeddings:
    """Carga y maneja embeddings GloVe para búsqueda semántica"""

    def __init__(self, glove_path: str = 'data/vocab/glove.6B.50d.txt'):
        self.glove_path = glove_path
        self.embeddings_dict = {}
        self.dimension = 50
        self.load_embeddings()

    def load_embeddings(self):
        """Carga los embeddings desde el archivo GloVe"""
        logger.info(f"Cargando embeddings GloVe desde {self.glove_path}...")

        if not os.path.exists(self.glove_path):
            raise FileNotFoundError(f"No se encontró el archivo {self.glove_path}")

        with open(self.glove_path, 'r', encoding='utf-8') as f:
            for line in f:
                values = line.split()
                word = values[0]
                vector = np.asarray(values[1:], dtype='float32')
                self.embeddings_dict[word] = vector

        logger.info(f"Cargados {len(self.embeddings_dict)} embeddings de dimensión {self.dimension}")

    def get_vector(self, word: str) -> Optional[np.ndarray]:
        """Obtiene el vector de una palabra"""
        return self.embeddings_dict.get(word.lower())

    def sentence_embedding(self, sentence: str) -> np.ndarray:
        """Genera embedding promedio para una oración"""
        import re

        # Limpiar y tokenizar
        sentence = sentence.lower()
        words = re.findall(r'\b\w+\b', sentence)

        word_vectors = []
        for word in words:
            vector = self.get_vector(word)
            if vector is not None:
                word_vectors.append(vector)

        if not word_vectors:
            return np.zeros(self.dimension)

        return np.mean(word_vectors, axis=0)

    def find_similar_words(self, word: str, top_n: int = 10) -> List[tuple]:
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


class DomainGloveVectorStore:
    """
    Vector store que combina DomainVectorStore con GloVe embeddings
    Detecta dominio por prefijo del nombre de la CARPETA
    Lee los archivos procesados por process_files.py
    Usa GloVe para embeddings (más ligero que fastembed)
    """

    DOMAINS = {
        'cultural': ['literature', 'monuments', 'movie_reviews'],
        'environmental': ['ecology'],
        'general': ['disasters'],
        'legal': ['contracts', 'judicial', 'legislation'],
        'lifestyle': ['recipes'],
        'medical': ['diseases', 'drug_safety', 'health_news'],
        'stem': ['astronomy_detailed'],
        'technical': ['software']
    }

    def __init__(self, base_path: str = "data/vocab", glove_model: Optional[GloVeEmbeddings] = None, max_tokens: int = 500, max_docs_per_domain: int = 20):
        self.base_path = Path(base_path)
        self.processed_path = self.base_path / "_processed_txt"
        
        # Usar GloVe en lugar de fastembed
        if glove_model is None:
            self.glove = GloVeEmbeddings()
        else:
            self.glove = glove_model
            
        self.max_tokens = max_tokens
        self.max_docs_per_domain = max_docs_per_domain

        self.stores: Dict[str, Dict] = {}
        for domain in self.DOMAINS:
            self.stores[domain] = {'documents': [],
                                   'embeddings': [], 
                                   'embeddings_matrix': None,
                                   'metadata': []}

        self._load_processed_documents()

    def _truncate_to_tokens(self, text: str, max_tokens: int = 500) -> str:
        """Trunca texto a aproximadamente max_tokens (1 token ≈ 4 chars)"""
        max_chars = max_tokens * 4
        if len(text) > max_chars:
            truncated = text[:max_chars]
            last_space = truncated.rfind(' ')
            if last_space > 0:
                truncated = truncated[:last_space]
            return truncated + "..."
        return text

    def _extract_domain_and_subdomain_from_folder(self, folder_path: Path) -> tuple:
        """Detecta dominio y subdominio basado en el nombre de la CARPETA"""
        folder_name = folder_path.name.lower()

        for domain, subdomains in self.DOMAINS.items():
            for subdomain in subdomains:
                expected_prefix = f"{domain}_{subdomain}"
                if folder_name.startswith(expected_prefix):
                    return domain, subdomain

        return None, None

    def _load_processed_documents(self):
        """Lee documentos desde _processed_txt y carga embeddings con GloVe"""
        if not self.processed_path.exists():
            print(f"⚠️ Carpeta no encontrada: {self.processed_path}")
            print("   Ejecuta process_files.py primero para procesar los documentos")
            return

        txt_files = list(self.processed_path.glob("*.txt"))
        if not txt_files:
            print(f"⚠️ No hay archivos en {self.processed_path}")
            return

        print(f"📁 Cargando hasta {self.max_docs_per_domain} docs/dominio con GloVe...")
        doc_count_per_domain = {domain: 0 for domain in self.DOMAINS}

        for txt_path in txt_files:
            try:
                with open(txt_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                # Extraer dominio del nombre: {dominio}_{subdominio}_{nombre}.txt
                parts = txt_path.stem.split('_', 2)
                if len(parts) < 2:
                    continue

                domain = parts[0].lower()
                subdomain = parts[1].lower() if len(parts) > 1 else 'unknown'

                if domain not in self.stores:
                    continue
                
                # Limitar docs por dominio para optimizar búsqueda
                if doc_count_per_domain[domain] >= self.max_docs_per_domain:
                    continue
                doc_count_per_domain[domain] += 1

                # Extraer el texto real (después de la cabecera)
                lines = content.split('\n')
                text_lines = []
                in_header = True
                for line in lines:
                    if in_header and line.startswith('# DOCUMENTO:'):
                        continue
                    if in_header and line.startswith('# DOMINIO:'):
                        continue
                    if in_header and line.startswith('# SUBDOMINIO:'):
                        continue
                    if in_header and line.startswith('# TOKEN_LIMIT:'):
                        continue
                    if in_header and line.startswith('=' * 80):
                        in_header = False
                        continue
                    if not in_header:
                        text_lines.append(line)

                document_text = '\n'.join(text_lines).strip()

                if not document_text:
                    continue

                # Truncar a max_tokens
                document_text = self._truncate_to_tokens(document_text, self.max_tokens)

                self.stores[domain]['documents'].append(document_text)
                self.stores[domain]['metadata'].append({
                    'source': txt_path.name,
                    'domain': domain,
                    'subdomain': subdomain
                })

                # Generar embedding usando GloVe (más ligero)
                try:
                    embedding = self.glove.sentence_embedding(document_text)
                    self.stores[domain]['embeddings'].append(embedding)
                except Exception as e:
                    print(f"   ⚠️ Error embedding {txt_path.name}: {e}")

            except Exception as e:
                print(f"❌ Error cargando {txt_path.name}: {e}")

        # Pre-computar matrices de embeddings para búsqueda vectorizada
        for domain in self.DOMAINS:
            if self.stores[domain]['embeddings']:
                self.stores[domain]['embeddings_matrix'] = np.vstack(self.stores[domain]['embeddings'])
        
        # Mostrar estadísticas
        for domain in self.DOMAINS:
            if self.stores[domain]['documents']:
                print(f"   ✅ {domain}: {len(self.stores[domain]['documents'])} documentos")

    def _get_scope_indices(self, domain: str, subdomain: Optional[str] = None) -> List[int]:
        """Devuelve los índices del dominio o del subdominio solicitado."""
        if domain not in self.stores:
            return []

        metadata = self.stores[domain]['metadata']
        if subdomain is None:
            return list(range(len(metadata)))

        scope_indices = [
            idx for idx, item in enumerate(metadata)
            if item.get('subdomain') == subdomain
        ]

        if scope_indices:
            return scope_indices

        return list(range(len(metadata)))

    def search(
        self,
        query: str,
        domain: str,
        top_k: int = 3,
        threshold: float = 0.2,
        subdomain: Optional[str] = None,        
    ) -> List[Dict[str, Any]]:
        """Búsqueda vectorizada usando GloVe embeddings y similitud coseno."""
        if domain not in self.stores or not self.stores[domain]['embeddings']:
            return []

        scope_indices = self._get_scope_indices(domain, subdomain)
        if not scope_indices:
            return []

        query_embedding = self.glove.sentence_embedding(query)
        query_embedding = np.asarray(query_embedding, dtype=np.float32)
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        embeddings_matrix = self.stores[domain]['embeddings_matrix']
        if embeddings_matrix is None:
            return []

        scope_embeddings = embeddings_matrix[scope_indices]
        if scope_embeddings.size == 0:
            return []

        query_norm = np.linalg.norm(query_embedding)
        if query_norm == 0.0:
            return []

        doc_norms = np.linalg.norm(scope_embeddings, axis=1)
        denom = doc_norms * query_norm
        similarities = np.zeros(len(scope_embeddings), dtype=np.float32)
        valid = denom > 0
        if np.any(valid):
            similarities[valid] = (
                scope_embeddings[valid].dot(query_embedding.ravel()) / denom[valid]
            )

        if len(similarities) == 0:
            return []

        top_k = max(1, min(top_k, len(similarities)))
        if len(similarities) > top_k * 4:
            candidate_indices = np.argpartition(similarities, -top_k)[-top_k:]
            ordered_local_indices = candidate_indices[np.argsort(similarities[candidate_indices])[::-1]]
        else:
            ordered_local_indices = np.argsort(similarities)[-top_k:][::-1]

        results = []
        for local_idx in ordered_local_indices:
            if similarities[local_idx] >= threshold:
                idx = scope_indices[local_idx]
                results.append({
                    'content': self.stores[domain]['documents'][idx],
                    'score': float(similarities[local_idx]),
                    'metadata': self.stores[domain]['metadata'][idx],
                })
        return results

    def format_context(
        self,
        query: str,
        domain: str,
        top_k: int = 3,
        subdomain: Optional[str] = None,
    ) -> str:
        """Formatea los documentos más relevantes como contexto."""
        results = self.search(query, domain, top_k, subdomain=subdomain)

        if not results:
            return f"⚠️ Sin documentos relevantes para dominio '{domain}'"

        context_parts = []
        for i, result in enumerate(results, 1):
            source = result['metadata'].get('source', 'unknown')
            subdomain_name = result['metadata'].get('subdomain', 'unknown')
            score = result['score']
            content = result['content']

            context_parts.append(f"""
[Documento {i}] Fuente: {source} | Subdominio: {subdomain_name} | Relevancia: {score:.3f}
{content}
""")
        return "\n---\n".join(context_parts)

    def get_domain_stats(self) -> Dict[str, int]:
        return {domain: len(self.stores[domain]['documents']) for domain in self.stores}


class RAGDomainGloveAgent(GenSIEAgent):
    """
    Agente RAG que filtra contexto por dominio usando GloVe embeddings
    Más ligero y rápido que fastembed
    Lee directamente los archivos ya procesados
    """

    DOMAINS = ['cultural', 'environmental', 'general',
               'legal', 'lifestyle', 'medical', 'stem', 'technical']

    def __init__(self):
        self.client = OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:1234/v1"),
            api_key=os.getenv("OPENAI_API_KEY", "sk-dummy") #,
            # timeout=120
        )

        print("⏱️ Inicializando vectorstore con GloVe...")
        
        # Inicializar GloVe
        glove_file = 'data/vocab/glove.6B.50d.txt'
        if not os.path.exists(glove_file):
            logger.warning(f"No se encontró {glove_file}, intentando descomprimir...")
            self._load_glove_embeddings()
        
        self.glove = GloVeEmbeddings(glove_file)
        
        # Crear vector store con GloVe
        self.vector_store = DomainGloveVectorStore(
            base_path="data/vocab",
            glove_model=self.glove,
            max_tokens=300,
            max_docs_per_domain=5  # Limitar docs por dominio para búsqueda rápida
        )
        
        self.system_prompt = self._load_system_prompt()

        # Parámetros desde .env
        self.temperature = float(os.getenv("TEMPERATURE", "0.0"))
        self.top_p = float(os.getenv("TOP_P", "1.0"))
        self.frequency_penalty = float(os.getenv("FREQUENCY_PENALTY", "0.0"))
        self.presence_penalty = float(os.getenv("PRESENCE_PENALTY", "0.0"))
        self.seed = int(os.getenv("SEED", "42"))
        self.max_tokens = int(os.getenv("MAX_TOKENS", "8192"))

        # Cache de prompts para evitar reconstrucción
        self._schema_cache = {}

    def _load_glove_embeddings(self):
        """Carga embeddings GloVe desde zip si es necesario"""
        import zipfile
        logger.info("Descomprimiendo GloVe embeddings...")
        zip_path = "data/vocab/glove.6B.50d.zip"
        if os.path.exists(zip_path):
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall("data/vocab/")
            logger.info("¡Descompresión completada!")
        else:
            raise FileNotFoundError(f"No se encontró {zip_path}")

    def _load_system_prompt(self) -> str:
        prompt_path = Path(__file__).parent / 'system_prompt_rag.md'
        if prompt_path.exists():
            return prompt_path.read_text(encoding='utf-8')
        # System prompt por defecto si no existe el archivo
        return """Eres un asistente experto en extracción de información.
        Extrae la información solicitada del texto del usuario según el esquema JSON proporcionado.
        Responde SOLO con el JSON válido, sin texto adicional."""

    def _extract_domain_from_task(self, task: Task) -> str:
        """Extracción rápida de dominio"""
        # Metadata primero (más rápido)
        if hasattr(task, 'metadata') and isinstance(task.metadata, dict):
            domain = task.metadata.get('domain', '').lower()
            if domain in self.DOMAINS:
                return domain
        # Buscar en task.id
        task_id = getattr(task, 'id', '').lower()
        for domain in self.DOMAINS:
            if domain in task_id:
                return domain
        return 'general'  # Default a general si no se encuentra

    def _extract_subdomain_from_task(self, task: Task, domain: str) -> Optional[str]:
        """Extrae subdominio de metadata o task.id"""
        if hasattr(task, 'metadata') and isinstance(task.metadata, dict):
            metadata_subdomain = str(task.metadata.get('subdomain', '')).strip().lower()
            if metadata_subdomain:
                return metadata_subdomain

        task_id = str(getattr(task, 'id', '')).lower()
        
        # Buscar subdominios disponibles para este dominio
        available_subdomains = self.vector_store.DOMAINS.get(domain, [])
        
        for subdomain in available_subdomains:
            if subdomain in task_id:
                return subdomain

        return None

    def _build_request_messages(self, task: Task, domain: str):
        """Construye los mensajes para la API"""
        # Extraer subdominio si existe
        subdomain = self._extract_subdomain_from_task(task, domain)
        
        # Obtener contexto del vector store
        glossary = self.vector_store.format_context(
            task.get_input_prompt(), 
            domain, 
            top_k=3,  # GloVe puede usar top_k más alto porque es más rápido
            subdomain=subdomain
        )
        
        # Para debug
        # print(f"🔍 [{domain.upper()}]", end="")
        # if subdomain:
        #     print(f"/{subdomain}", end="")
        print(f" - Glosario obtenido")
        # print(glossary)  
        
        # Construir user prompt con el glosario
        user_prompt = f"""## DOMINIO: {domain.upper()}
## GLOSARIO DE REFERENCIA
{glossary}

## TAREA		
{task.instruction}"""

        # Cache para schema_str
        schema_key = getattr(task, 'id', 'unknown')
        if schema_key not in self._schema_cache:
            self._schema_cache[schema_key] = json.dumps(
                task.target_schema, ensure_ascii=False, indent=2
            )
        schema_str = self._schema_cache[schema_key]

        # Reemplazar placeholders en system prompt        
        system_prompt = self.system_prompt.replace(            
            "{schema}", schema_str
        ).replace(
            "{context}", task.input_text
        )

        return system_prompt, user_prompt

    def run(self, task: Task, model: str) -> Dict[str, Any]:
        """Ejecuta la extracción usando el modelo y el contexto del dominio"""
        start_time = time.time()

        domain = self._extract_domain_from_task(task)
        task_id = getattr(task, 'id', 'unknown')

        system_prompt, enhanced_prompt = self._build_request_messages(task, domain)

        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": enhanced_prompt},
                ],
                temperature=self.temperature,
                top_p=self.top_p,
                frequency_penalty=self.frequency_penalty,
                presence_penalty=self.presence_penalty,
                seed=self.seed,
                max_tokens=self.max_tokens,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "extraction",
                        "schema": task.target_schema,
                        "strict": True,
                    },
                },
                stream=False
            )

            elapsed = time.time() - start_time
            print(f"⏱️ Completado en {elapsed:.2f}s")

            content = response.choices[0].message.content
            return json.loads(content)
            
        except (json.JSONDecodeError, AttributeError, IndexError) as e:
            return {"error": f"Failed to parse model response: {str(e)}"}
        except Exception as e:
            elapsed = time.time() - start_time
            print(f"⏱️ Error in {elapsed:.2f}s")
            logger.error(f"Error in run: {e}")
            return {"error": str(e)}