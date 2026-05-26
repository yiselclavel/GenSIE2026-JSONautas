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
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import FastEmbedEmbeddings
# from langchain_community.vectorstores import FAISS
# from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from fastembed import TextEmbedding
from gensie.eval import Evaluator
from gensie.process_files import TextChunker
# import faiss
# import re  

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
    Lee los archivos procesados por process_files.py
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
    
    def __init__(self, base_path: str = "data/vocab", embedding_model=None, max_tokens: int = 1000):        
        self.base_path = Path(base_path)
        self.processed_path = self.base_path / "_processed_txt"
        self.embedding_model = embedding_model
        self.max_tokens = max_tokens
        
        self.stores: Dict[str, Dict] = {}
        for domain in self.DOMAINS:
            self.stores[domain] = {'documents': [], 'embeddings': [], 'metadata': []}
        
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
        """Lee documentos desde _processed_txt y carga el embedding"""
        if not self.processed_path.exists():
            print(f"⚠️ Carpeta no encontrada: {self.processed_path}")
            print("   Ejecuta process_files.py primero para procesar los documentos")
            return
        
        txt_files = list(self.processed_path.glob("*.txt"))
        if not txt_files:
            print(f"⚠️ No hay archivos en {self.processed_path}")
            return
        
        print(f"📁 Cargando {len(txt_files)} documentos procesados...")
        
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
                
                # Generar embedding
                try:
                    embedding = list(self.embedding_model._model.embed([document_text]))[0]
                    self.stores[domain]['embeddings'].append(embedding)
                except Exception as e:
                    print(f"   ⚠️ Error embedding {txt_path.name}: {e}")
                    
            except Exception as e:
                print(f"❌ Error cargando {txt_path.name}: {e}")
        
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
        threshold: float = 0.25,
        subdomain: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Búsqueda usando cosine_similarity de eval.py."""
        if domain not in self.stores or not self.stores[domain]['embeddings']:
            return []

        scope_indices = self._get_scope_indices(domain, subdomain)
        if not scope_indices:
            return []

        # Generar embedding de la query usando embed_query
        query_embedding_list = self.embedding_model.embed_query(query)

        # Si embed_query devuelve lista, convertir a numpy si es necesario
        if isinstance(query_embedding_list, np.ndarray):
            query_embedding_list = query_embedding_list.tolist()

        # Calcular similitud usando cosine_similarity de eval.py
        similarities = []
        for idx in scope_indices:
            doc_emb = self.stores[domain]['embeddings'][idx]
            doc_emb_list = doc_emb.tolist() if hasattr(doc_emb, 'tolist') else doc_emb
            similarity = cosine_similarity(query_embedding_list, doc_emb_list)
            similarities.append(similarity)

        top_indices = np.argsort(similarities)[-top_k:][::-1]

        results = []
        for local_idx in top_indices:
            idx = scope_indices[local_idx]
            if similarities[local_idx] >= threshold:
                results.append(
                    {
                        'content': self.stores[domain]['documents'][idx],
                        'score': similarities[local_idx],
                        'metadata': self.stores[domain]['metadata'][idx],
                    }
                )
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
            subdomain = result['metadata'].get('subdomain', 'unknown')
            score = result['score']
            content = result['content']
            
            context_parts.append(f"""
[Documento {i}] Fuente: {source} | Subdominio: {subdomain} | Relevancia: {score:.3f}
{content}
""")        
        return "\n---\n".join(context_parts)
    
    def get_domain_stats(self) -> Dict[str, int]:
        return {domain: len(self.stores[domain]['documents']) for domain in self.stores}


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
            timeout=300
        )
        
        print("⏱️ Inicializando vectorstore (leyendo documentos procesados)...")
        # evaluator = Evaluator(model_name="BAAI/bge-small-en-v1.5")
        # wrapped_embedding_model = FastEmbedEmbeddingsWrapper(evaluator.model)    
        self.vector_store = DomainVectorStore(
            base_path="data/vocab",
            embedding_model=self._create_embedding_model(),
            max_tokens=300
        )
        # self.vector_store: Optional[DomainVectorStore] = None
        # self._vector_store_init_error: Optional[str] = None
        # self.vector_store = DomainVectorStore(
        #     base_path="data/vocab",
        #     model_name="BAAI/bge-small-en-v1.5"
        # )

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

    def _create_embedding_model(self) -> Embeddings:
        evaluator = Evaluator(model_name="BAAI/bge-small-en-v1.5")
        if evaluator.model is None:
            return FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
        return FastEmbedEmbeddingsWrapper(evaluator.model)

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

    def _truncate_text(self, text: str, max_chars: int) -> str:
        if len(text) <= max_chars:
            return text
        return f"{text[:max_chars].rstrip()}\n[TRUNCADO]"

    def _extract_subdomain_from_task(self, task: Task, domain: str) -> Optional[str]:
        if hasattr(task, 'metadata') and isinstance(task.metadata, dict):
            metadata_subdomain = str(task.metadata.get('subdomain', '')).strip().lower()
            if metadata_subdomain:
                return metadata_subdomain

        task_id = str(getattr(task, 'id', '')).lower()
        if self.vector_store is None:
            return None

        stores = getattr(self.vector_store, 'stores', {})
        available_subdomains = [
            item.get('subdomain')
            for item in stores.get(domain, {}).get('metadata', [])
            if item.get('subdomain')
        ]
        unique_subdomains = []
        for subdomain in available_subdomains:
            if subdomain not in unique_subdomains:
                unique_subdomains.append(subdomain)

        for subdomain in unique_subdomains:
            if subdomain in task_id:
                return subdomain

        task_tokens = [token for token in task_id.split('_') if token]
        for token in task_tokens:
            for subdomain in unique_subdomains:
                if token in subdomain:
                    return subdomain

        return None

    def _build_request_messages(self, task: Task, domain: str):
        glossary = ""
        subdomain = None
        if self.vector_store is not None:
            subdomain = self._extract_subdomain_from_task(task, domain)
            glossary = self.vector_store.format_context(
                task.get_input_prompt(), domain, top_k=1, subdomain=subdomain
            )
            print("Glosario añadido.")  
        glossary = self._truncate_text(glossary, 1000)
        print(glossary)  # Debug: mostrar el glosario generado
        
        user_prompt = task.instruction

        schema_key = getattr(task, 'id', 'unknown')
        if schema_key not in self._schema_cache:
            self._schema_cache[schema_key] = json.dumps(
                task.target_schema, ensure_ascii=False, indent=2
            )
        schema_str = self._schema_cache[schema_key]

        system_prompt = self.system_prompt.replace(
            "{instruction}", task.instruction
        ).replace(
            "{schema}", schema_str
        ).replace(
            "{context}", task.input_text
        ).replace(
            "{glossary}", glossary
        )

        return system_prompt, user_prompt
 
    def run(self, task: Task, model: str) -> Dict[str, Any]:
        start_time = time.time()

        domain = self._extract_domain_from_task(task)
        task_id = getattr(task, 'id', 'unknown')
        print(f"🔍 [{domain.upper()}] {task_id}")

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
            # Fallback for unexpected API errors
            return {"error": f"Failed to parse model response: {str(e)}"}
        except Exception as e:
            elapsed = time.time() - start_time
            print(f"⏱️ Error in {elapsed:.2f}s")
            logger.error(f"Error in run: {e}")
            return {"error": str(e)}