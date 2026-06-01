# import pickle
import time
import threading
import numpy as np
import json
import os
import logging
from gensie.agent import GenSIEAgent
from gensie.task import Task
from openai import OpenAI
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from pathlib import Path
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from fastembed import TextEmbedding
from gensie.eval import Evaluator
# from gensie.process_files import TextChunker
import faiss
import re  

load_dotenv(override=False)
logger = logging.getLogger("gensie")


class FastEmbedEmbeddingsWrapper(FastEmbedEmbeddings):
    """Wrapper que usa el modelo TextEmbedding existente de fastembed"""

    def __init__(self, text_embedding_model: Optional[TextEmbedding]):
        super().__init__(model_name="BAAI/bge-small-en-v1.5")  # Placeholder
        if text_embedding_model is None:
            raise ValueError("text_embedding_model must not be None")
        self._model = text_embedding_model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed documents usando el modelo compartido"""
        embeddings = list(self._model.embed(texts))
        return [emb.tolist() for emb in embeddings]

    def embed_query(self, text: str) -> List[float]:
        """Embed query usando el modelo compartido"""
        embeddings = list(self._model.embed([text]))
        return embeddings[0].tolist()


class FAISSVectorStore:
    """
    Vector store optimizado: UN índice FAISS con filtrado por metadata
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

    def __init__(self, base_path: str = "data/vocab", embedding_model: Optional[Embeddings] = None, model_name: str = "BAAI/bge-small-en-v1.5", chunk_method: str = "tokens", lazy: bool = False):
        self.base_path = Path(base_path)
        self.processed_path = self._resolve_processed_path(chunk_method)
        self.chunks_cache_path = self.processed_path / \
            f"_chunks_cache_{chunk_method}.pkl"
        self.faiss_index_path = self.processed_path / \
            f"faiss_index_{chunk_method}"
        self.chunk_method = chunk_method  # 'tokens', 'sentences', 'paragraphs'
        self.lazy = lazy

        self.vectorstore: Optional[FAISS] = None
        self.embedding_model: Optional[Embeddings] = embedding_model
        self._fallback_documents: List[Document] = []

        self._load_fallback_documents()

        if not lazy:
            self._initialize_vectorstore(model_name)

    def _resolve_processed_path(self, chunk_method: str) -> Path:
        """Resuelve la ruta de archivos procesados usando el mejor candidato disponible."""
        candidates = [
            self.base_path / f"_processed_txt {chunk_method.upper()} 30",
            self.base_path / "_processed_txt SENTENCES 30"            
        ]

        for candidate in candidates:
            if candidate.exists() and any(candidate.glob("*.txt")):
                return candidate

        return self.base_path / f"_processed_txt {chunk_method.upper()} 30"

    def _load_fallback_documents(self) -> List[Document]:
        """Carga los documentos procesados una vez para búsquedas de respaldo."""
        if self._fallback_documents:
            return self._fallback_documents

        if not self.processed_path.exists():
            raise FileNotFoundError(f"Carpeta no encontrada: {self.processed_path}")

        documents = []
        txt_files = list(self.processed_path.glob("*.txt"))
        for txt_path in txt_files:
            try:
                with open(txt_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                parts = txt_path.stem.split('_', 2)
                subdomain = parts[1].lower() if len(parts) > 1 else 'unknown'
                domain = self._get_domain_for_subdomain(subdomain)

                pattern = r'## CHUNK \d+ [^\n]*\n(.*?)\n---'
                matches = re.findall(pattern, content, re.DOTALL)

                for i, chunk_content in enumerate(matches):
                    chunk_content = chunk_content.strip()
                    if not chunk_content:
                        continue

                    documents.append(Document(
                        page_content=chunk_content,
                        metadata={
                            'source': txt_path.name,
                            'subdomain': subdomain,
                            'domain': domain,
                            'chunk_index': i,
                            'chunk_method': self.chunk_method,
                        },
                    ))
            except Exception as e:
                logger.error(f"Error cargando fallback en {txt_path.name}: {e}")

        self._fallback_documents = documents
        return documents

    def _initialize_vectorstore(self, model_name: str):
        """Carga rápida desde caché o creación única"""
        start = time.time()

        if self.embedding_model is None:
            self.embedding_model = FastEmbedEmbeddings(
                model_name=model_name,
                cache_dir=str(self.processed_path / "embedding_cache")
            )
        assert self.embedding_model is not None

        if self.faiss_index_path.exists() and (self.faiss_index_path / "index.faiss").exists():
            print(
                f"📂 Cargando FAISS desde caché (método: {self.chunk_method})...")
            self.vectorstore = FAISS.load_local(
                str(self.faiss_index_path),
                self.embedding_model,
                allow_dangerous_deserialization=True
            )
        else:
            print(
                f"🔨 Creando FAISS por primera vez (método: {self.chunk_method})...")
            self._create_faiss()

        print(f"✅ VectorStore listo en {time.time() - start:.2f}s")

    def _create_faiss(self):
        """
        Lee los chunks ya creados por process_files.py (NO crea nuevos chunks)
        """
        documents = self._load_fallback_documents()
        print(f"📁 Leyendo chunks preprocesados (método original: {self.chunk_method})")
        print(f"📄 {len(documents)} chunks leídos desde archivos procesados")

        if not documents:
            raise ValueError("No se encontraron chunks. Ejecuta process_files.py primero")

        assert self.embedding_model is not None

        texts = [doc.page_content for doc in documents]
        embeddings_list = self.embedding_model.embed_documents(texts)
        embeddings_array = np.array(embeddings_list).astype('float32')

        faiss.normalize_L2(embeddings_array)

        dimension = embeddings_array.shape[1]
        index = faiss.IndexHNSWFlat(dimension, 32)
        index.hnsw.efConstruction = 40
        index.hnsw.efSearch = 16
        index.add(embeddings_array)

        unique_ids = [f"sentences-{i}" for i in range(len(documents))]
        self.vectorstore = FAISS.from_embeddings(
            text_embeddings=list(zip(texts, embeddings_list)),
            embedding=self.embedding_model,
            metadatas=[doc.metadata for doc in documents],
            ids=unique_ids,
        )
        self.vectorstore.index = index

        self.vectorstore.save_local(str(self.faiss_index_path))
        print(f"💾 FAISS guardado en disco (método: {self.chunk_method})")

    def _get_domain_for_subdomain(self, subdomain: str) -> str:
        """Mapeo rápido de subdominio a dominio"""
        for domain, subdomains in self.DOMAINS.items():
            if subdomain in subdomains:
                return domain
        return 'unknown'

    def _fallback_search(self, query: str, domain: str, top_k: int = 3) -> List[str]:
        """Búsqueda de respaldo basada en coincidencias de términos sobre los chunks cargados."""
        query_tokens = [token for token in re.findall(r"[a-z0-9áéíóúüñ]+", query.lower()) if token]
        if not query_tokens:
            return []

        scored = []
        for doc in self._fallback_documents:
            if domain and doc.metadata.get('domain') != domain:
                continue

            text = doc.page_content.lower()
            score = sum(1 for token in query_tokens if token in text)
            if score > 0:
                scored.append((score, doc))

        scored.sort(key=lambda item: (-item[0], item[1].metadata.get('chunk_index', 0)))
        return [doc.page_content for _, doc in scored[:top_k]]

    def search(self, query: str, domain: str, top_k: int = 3) -> List[str]:
        """
        Búsqueda ultra rápida con índice HNSW o respaldo léxico.
        """
        if self.vectorstore is None:
            return self._fallback_search(query, domain, top_k)

        try:
            assert self.embedding_model is not None
            query_embedding = self.embedding_model.embed_query(query)
            query_array = np.array([query_embedding]).astype('float32')
            faiss.normalize_L2(query_array)

            scores, indices = self.vectorstore.index.search(
                query_array, top_k * 3)

            results = []
            for _, idx in zip(scores[0], indices[0]):
                docstore_id = self.vectorstore.index_to_docstore_id.get(int(idx))
                if docstore_id is None:
                    continue

                doc = self.vectorstore.docstore.search(docstore_id)
                if isinstance(doc, Document) and doc.metadata.get('domain') == domain:
                    results.append(doc.page_content)
                    if len(results) >= top_k:
                        break

            return results

        except Exception as e:
            logger.error(f"Error en búsqueda: {e}")
            return self._fallback_search(query, domain, top_k)

    def format_context(self, query: str, domain: str, top_k: int = 3) -> str:
        """Formatea contexto"""
        chunks = self.search(query, domain, top_k)

        if not chunks:
            return f"⚠️ Sin contexto para dominio '{domain}'"

        truncated_chunks = []
        for i, chunk in enumerate(chunks, 1):
            truncated = self._truncate_text(chunk, max_tokens=500)
            truncated_chunks.append(f"[{domain.upper()}-{i}] {truncated}")

        return "\n---\n".join(truncated_chunks)

    def _truncate_text(self, text: str, max_tokens: int = 500) -> str:
        """Truncado rápido"""
        max_chars = max_tokens * 4
        if len(text) > max_chars:
            return text[:max_chars].rsplit(' ', 1)[0] + "..."
        return text


class RAGDomainChunkingAgent(GenSIEAgent):
    """Agente RAG optimizado """

    DOMAINS = ['cultural', 'environmental', 'general',
               'legal', 'lifestyle', 'medical', 'stem', 'technical']

    def __init__(self):
        self.client = OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:1234/v1"),
            api_key=os.getenv("OPENAI_API_KEY", "sk-dummy"),
            timeout=120
        )

        self.vector_store: Optional[FAISSVectorStore] = None
        self._vector_store_init_error: Optional[str] = None
        self._vector_store_lock = threading.Lock()
        self._vector_store_init_thread: Optional[threading.Thread] = None

        self.system_prompt = self._load_system_prompt()

        # Parámetros desde .env
        self.temperature = float(os.getenv("TEMPERATURE", "0.0"))
        self.top_p = float(os.getenv("TOP_P", "1.0"))
        self.frequency_penalty = float(os.getenv("FREQUENCY_PENALTY", "0.0"))
        self.presence_penalty = float(os.getenv("PRESENCE_PENALTY", "0.0"))
        self.seed = int(os.getenv("SEED", "42"))

        # Cache de prompts para evitar reconstrucción
        self._schema_cache = {}

    def _create_embedding_model(self) -> Embeddings:
        evaluator = Evaluator(model_name="BAAI/bge-small-en-v1.5")
        if evaluator.model is None:
            return FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
        return FastEmbedEmbeddingsWrapper(evaluator.model)

    def _ensure_vector_store(self) -> None:
        if self.vector_store is not None:
            return

        with self._vector_store_lock:
            if self.vector_store is not None:
                return

            if self._vector_store_init_thread is not None and self._vector_store_init_thread.is_alive():
                return

            try:
                self.vector_store = DomainVectorStore(
                    base_path="data/vocab",
                    embedding_model=None,
                    chunk_method='sentences',
                    lazy=True,
                )
            except Exception as e:
                self._vector_store_init_error = str(e)
                logger.exception("Error creando vectorstore de respaldo")
                self.vector_store = None
                return

            def _init_vector_store() -> None:
                try:
                    print("⏱️ Inicializando vectorstore...")
                    self.vector_store.embedding_model = self._create_embedding_model()
                    self.vector_store._initialize_vectorstore("BAAI/bge-small-en-v1.5")
                    self._vector_store_init_error = None
                except Exception as e:
                    self._vector_store_init_error = str(e)
                    logger.exception("Error inicializando vectorstore")
                finally:
                    self._vector_store_init_thread = None

            self._vector_store_init_error = "Vectorstore inicializándose en segundo plano..."
            self._vector_store_init_thread = threading.Thread(
                target=_init_vector_store,
                name="vectorstore-init",
            )
            self._vector_store_init_thread.start()

    def _load_system_prompt(self) -> str:
        prompt_path = Path(__file__).parent / 'system_prompt_rag.md'
        if prompt_path.exists():
            return prompt_path.read_text(encoding='utf-8')
        return ""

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
        return 'unknown'

    def build_prompt(self, user_prompt: str, domain: str) -> str:
        """Construcción rápida de prompt"""
        self._ensure_vector_store()

        if self.vector_store is None:
            context = (
                f"⚠️ Vectorstore no disponible: "
                f"{self._vector_store_init_error or 'error desconocido'}"
            )
        else:
            context = self.vector_store.format_context(
                user_prompt, domain, top_k=2)

        prompt = f"""## DOMINIO: {domain.upper()}
## CONTEXTO
{context}

## TAREA
{user_prompt}"""

        return prompt

    def run(self, task: Task, model: str) -> Dict[str, Any]:
        start_time = time.time()

        domain = self._extract_domain_from_task(task)
        task_id = getattr(task, 'id', 'unknown')
        print(f"🔍 [{domain.upper()}] {task_id}")

        # Construir prompts
        user_prompt = task.get_input_prompt()
        enhanced_prompt = self.build_prompt(user_prompt, domain)

        # Cachear schema JSON
        schema_key = task_id
        if schema_key not in self._schema_cache:
            self._schema_cache[schema_key] = json.dumps(
                task.target_schema, ensure_ascii=False, indent=2
            )
        schema_str = self._schema_cache[schema_key]

        # System prompt con placeholders
        system_prompt = self.system_prompt.replace(
            "{instruction}", task.instruction
        ).replace(
            "{schema}", schema_str
        ).replace(
            "{context}", task.input_text
        )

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

        except Exception as e:
            logger.error(f"Error en run: {e}")
            return {"error": str(e)}
