import time
from gensie.agent import GenSIEAgent
from typing import List, Dict, Any, Optional
from fastembed import TextEmbedding
from dotenv import load_dotenv
from gensie.task import Task
from openai import OpenAI
import numpy as np
import json
import os
import logging
from pathlib import Path
from gensie.eval import cosine_similarity
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from fastembed import TextEmbedding
from gensie.eval import Evaluator
from gensie.process_files import TextChunker
import faiss
import re  

# print(" rag_domain_agent.py se está ejecutando", flush=True)

load_dotenv(override=True)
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



class DomainVectorStore:
    """
    Vector store que detecta dominio por prefijo del nombre de la CARPETA
    Lee los archivos procesados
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
    
    def __init__(self, base_path: str = "data/vocab", model_name: str = "BAAI/bge-small-en-v1.5"):
        self.base_path = Path(base_path)
        self.model = TextEmbedding(model_name=model_name)
        self.processed_path = self.base_path / "_processed_txt"
        # self.processed_path.mkdir(exist_ok=True)
        # SELECCIONAR método de chunking (puede ser "paragraphs", "sentences" o "tokens")                
        # self.chunker = TextChunker(chunk_method="paragraphs")
        # self.chunker = TextChunker(chunk_method="sentences")        
        self.chunker = TextChunker(chunk_method="tokens")
        
        self.stores: Dict[str, Dict] = {}
        for domain in self.DOMAINS.keys():
            self.stores[domain] = {'chunks': [], 'embeddings': [], 'metadata': []}
        
        # Cargar directamente los archivos procesados
        self._load_processed_files()
    
    def _extract_domain_and_subdomain_from_folder(self, folder_path: Path) -> tuple:
        """Detecta dominio y subdominio basado en el nombre de la CARPETA"""
        folder_name = folder_path.name.lower()
        
        for domain, subdomains in self.DOMAINS.items():
            for subdomain in subdomains:
                expected_prefix = f"{domain}_{subdomain}"
                if folder_name.startswith(expected_prefix):
                    return domain, subdomain
        
        return None, None
    
    def _load_processed_files(self):
        """Carga directamente los archivos TXT procesados"""
        if not self.processed_path.exists():
            print(f"⚠️ Carpeta de archivos procesados no encontrada: {self.processed_path}")
            return
        
        txt_files = list(self.processed_path.glob("*.txt"))
        
        if not txt_files:
            print(f"⚠️ No hay archivos procesados en {self.processed_path}")
            return
        
        # print(f"📁 Cargando {len(txt_files)} archivos procesados desde {self.processed_path}")
        
        for txt_path in txt_files:
            # Extraer dominio del nombre del archivo (formato: {dominio}_{subdominio}_{nombre}.txt)
            parts = txt_path.stem.split('_', 2)
            if len(parts) >= 2:
                domain = parts[0].lower()
                if domain in self.stores:
                    self._load_chunks_from_file(txt_path, domain)
    
    def _load_chunks_from_file(self, txt_path: Path, domain: str):
        """Lee chunks desde archivo TXT procesado y los añade a la store"""
        try:
            content = ""
            with open(txt_path, 'r', encoding='utf-8') as f:
                content = f.read()
            # print(f"   📄 Leyendo: {txt_path.name} (tamaño: {len(content)} caracteres)")
            # Extraer subdominio
            subdomain = None
            for line in content.split('\n')[:15]:
                if line.startswith('# SUBDOMINIO: '):
                    subdomain = line.split(': ')[1].strip().lower()
                    break
            
            chunks = []
                        
            # Este patrón captura cualquier cosa entre ## CHUNK y el siguiente ---
            pattern = r'## CHUNK \d+ [^\n]*\n(.*?)\n---'
            matches = re.findall(pattern, content, re.DOTALL)
            
            for i, chunk_content in enumerate(matches):
                chunk_content = chunk_content.strip()
                if chunk_content:
                    chunks.append({
                        'content': chunk_content,
                        'token_count': self.chunker.count_tokens(chunk_content),
                        'chunk_index': i
                    })
            
            # Si no encontró con el patrón, intentar dividir manualmente
            if not chunks and '## CHUNK' in content:
                parts = content.split('## CHUNK')
                for part in parts[1:]:
                    if '---' in part:
                        chunk_text = part.split('---')[0].strip()
                        # Eliminar la primera línea que contiene los metadatos
                        lines = chunk_text.split('\n')
                        if len(lines) > 1:
                            chunk_content = '\n'.join(lines[1:]).strip()
                        else:
                            chunk_content = chunk_text
                        
                        if chunk_content:
                            chunks.append({
                                'content': chunk_content,
                                'token_count': self.chunker.count_tokens(chunk_content),
                                'chunk_index': len(chunks)
                            })
                            
            # print(f"   📊 Encontrados {len(chunks)} chunks en {txt_path.name}")            
            # Generar embeddings para cada chunk
            for chunk in chunks:
                self.stores[domain]['chunks'].append(chunk['content'])
                self.stores[domain]['metadata'].append({
                    'source': txt_path.name,
                    'domain': domain,
                    'subdomain': subdomain,
                    'chunk_index': chunk['chunk_index'],
                    'token_count': chunk['token_count']
                })
                
                try:
                    embedding = list(self.model.embed([chunk['content']]))[0]
                    self.stores[domain]['embeddings'].append(embedding)
                except Exception as e:
                    print(f"⚠️ Error generando embedding para {txt_path.name}: {e}")
            
            # print(f"   ✅ Cargado: {txt_path.name} → {len(chunks)} chunks, dominio: {domain}, subdominio: {subdomain}")
            
        except Exception as e:
            print(f"❌ Error leyendo archivo procesado {txt_path.name}: {e}")
    
    def search(self, query: str, domain: str, top_k: int = 5, threshold: float = 0.25) -> List[Dict[str, Any]]:
        """Busca los chunks más similares a la query dentro del dominio especificado usando cosine_similarity de eval.py"""
        domain = domain.lower()
        
        if domain not in self.stores:
            print(f"⚠️ Dominio desconocido: {domain}")
            return []
        
        store = self.stores[domain]
        # print(f"   📊 Dominio '{domain}': {len(store['chunks'])} chunks, {len(store['embeddings'])} embeddings")
        if not store['embeddings']:
            print(f"⚠️ No hay embeddings para el dominio '{domain}'")
            return []
        
        # Generar embedding de la query
        query_embedding_gen = self.model.embed([query])
        query_embedding = list(query_embedding_gen)[0]  # Obtener el primer (y único) embedding
        query_embedding_list = query_embedding.tolist()  # Convertir numpy array a lista

        # print(f"   🧠 Embedding de la query: {query_embedding_list[:5]}...")
        # Calcular similitud usando cosine_similarity de eval.py
        similarities = []
        for chunk_emb in store['embeddings']:
            chunk_emb_list = chunk_emb.tolist()
            similarity = cosine_similarity(query_embedding_list, chunk_emb_list)
            similarities.append(similarity)
        # print(f"   🔍 Similitudes calculadas: {similarities[:5]}...")
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            if similarities[idx] >= threshold:
                results.append({
                    'content': store['chunks'][idx],
                    'score': similarities[idx],
                    'metadata': store['metadata'][idx],
                    'chunk_index': idx
                })
        
        return results
    
    def format_context(self, query: str, domain: str, top_k: int = 3) -> str:
        """Formatea los chunks más relevantes como contexto"""
        results = self.search(query, domain=domain, top_k=top_k)
        
        if not results:
            return f"⚠️ No se encontraron chunks relevantes para el dominio '{domain}'."
        
        context_parts = []
        for i, result in enumerate(results, 1):
            source = result['metadata'].get('source', 'unknown')
            subdomain = result['metadata'].get('subdomain', 'unknown')
            score = result['score']
            chunk_idx = result['metadata'].get('chunk_index', 0)
            token_count = result['metadata'].get('token_count', 0)
            content = result['content']
            
            context_parts.append(f"""
[Chunk {i}] Fuente: {source} | Subdominio: {subdomain} | Chunk #{chunk_idx + 1} | Tokens: {token_count} | Relevancia: {score:.3f}
{content}
""")
        
        return "\n---\n".join(context_parts)
    
    def get_domain_stats(self) -> Dict[str, int]:
        """Devuelve estadísticas de chunks por dominio"""
        return {
            domain: len(self.stores[domain]['chunks'])
            for domain in self.stores
        }


class RAGDomainAgent(GenSIEAgent):
    """
    Agente RAG que filtra contexto por dominio
    Lee directamente los archivos ya procesados
    """
        
    DOMAINS = ['cultural', 'environmental', 'general',
               'legal', 'lifestyle', 'medical', 'stem', 'technical']

    def __init__(self):
        self.client = OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:1234/v1"),
            api_key=os.getenv("OPENAI_API_KEY", "sk-dummy"),
            timeout=120
        )

        # self.vector_store: Optional[DomainVectorStore] = None
        # self._vector_store_init_error: Optional[str] = None
        self.vector_store = DirectVectorStore(
        base_path="data/vocab",
            embedding_model=wrapped_embedding_model,
            max_tokens=1000
        )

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

            try:
                print("⏱️ Inicializando vectorstore...")
                self.vector_store = DomainVectorStore(
                    base_path="data/vocab",
                    embedding_model=self._create_embedding_model(),
                    chunk_method='sentences'  # SELECCIONAR "paragraphs", "sentences" o "tokens"
                )
                self._vector_store_init_error = None
            except Exception as e:
                self._vector_store_init_error = str(e)
                logger.exception("Error inicializando vectorstore")
                self.vector_store = None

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
            # Obtener contexto del vectorstore
            context = self.vector_store.format_context(
                user_prompt, domain, top_k=2)

        # Prompt minimalista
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