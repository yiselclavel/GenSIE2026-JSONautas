from gensie.agent import GenSIEAgent
from typing import List, Dict, Any, Optional
from fastembed import TextEmbedding
from dotenv import load_dotenv
from gensie.task import Task
from gensie.agent import GenSIEAgent, Participant, ParticipantInfo, PipelineInfo
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity
from scipy import spatial
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
import json
import os
import logging
import sys
import csv
import xml.etree.ElementTree as ET
from pathlib import Path
print(" rag2_agent.py se está ejecutando", flush=True)


# Configurar logging
load_dotenv(override=True)
logger = logging.getLogger("gensie")
# logger.setLevel(logging.INFO)


load_dotenv(override=True)


class DomainVectorStore:
    """
    Vector store que detecta dominio por prefijo del nombre de la CARPETA (medical_* o legal_*)
    Busca recursivamente dentro de data/vocab/
    Soporta archivos: .txt, .tsv, .xml, .json
    """

    def __init__(self, base_path: str = "data/vocab", model_name: str = "BAAI/bge-small-en-v1.5"):
        self.base_path = Path(base_path)
        self.model = TextEmbedding(model_name=model_name)

        # Diccionario de stores por dominio
        self.stores: Dict[str, Dict] = {
            'medical': {'documents': [], 'embeddings': [], 'metadata': []},
            'legal': {'documents': [], 'embeddings': [], 'metadata': []}
        }

        # Cargar todos los documentos organizados por carpeta
        self._load_all_documents()

    def _extract_domain_from_folder(self, folder_path: Path) -> Optional[str]:
        """
        Detecta dominio basado en el prefijo del nombre de la CARPETA
        - medical_* → medical
        - legal_* → legal
        """
        folder_name = folder_path.name.lower()
        if folder_name.startswith('medical_'):
            return 'medical'
        elif folder_name.startswith('legal_'):
            return 'legal'
        return None

    def _read_txt_file(self, file_path: Path) -> str:
        """Lee archivo TXT"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()

    def _read_tsv_file(self, file_path: Path, max_rows: int = 50) -> str:
        """
        Lee archivo TSV (tab-separated values) y lo convierte a texto plano
        """
        content_lines = []
        content_lines.append(f"TSV File: {file_path.name}")

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                reader = csv.reader(f, delimiter='\t')
                rows = list(reader)

                if rows:
                    # Mostrar headers si existen
                    headers = rows[0]
                    content_lines.append(f"Columns: {' | '.join(headers)}")
                    content_lines.append("")

                    # Mostrar primeras filas (limitado)
                    for i, row in enumerate(rows[1:max_rows+1], 1):
                        content_lines.append(f"Row {i}: {' | '.join(row)}")

                    if len(rows) > max_rows + 1:
                        content_lines.append(
                            f"... y {len(rows) - max_rows - 1} filas más")

                return "\n".join(content_lines)
        except Exception as e:
            return f"Error reading TSV file {file_path.name}: {str(e)}"

    def _read_xml_file(self, file_path: Path, max_chars: int = 4000) -> str:
        """
        Lee archivo XML y extrae texto plano (elimina etiquetas)
        """
        content_lines = []
        content_lines.append(f"XML File: {file_path.name}")

        try:
            tree = ET.parse(file_path)
            root = tree.getroot()

            # Extraer texto de todos los elementos
            text_parts = []
            for elem in root.iter():
                if elem.text and elem.text.strip():
                    text_parts.append(f"{elem.tag}: {elem.text.strip()}")
                for attr, value in elem.attrib.items():
                    text_parts.append(f"@{attr}: {value}")

            full_text = "\n".join(text_parts)

            # Limitar longitud
            if len(full_text) > max_chars:
                full_text = full_text[:max_chars] + "\n...[truncated]"

            content_lines.append(full_text)
            return "\n".join(content_lines)

        except ET.ParseError as e:
            return f"Error parsing XML file {file_path.name}: {str(e)}"
        except Exception as e:
            return f"Error reading XML file {file_path.name}: {str(e)}"

    def _read_json_file(self, file_path: Path, max_chars: int = 4000) -> str:
        """
        Lee archivo JSON y lo convierte a texto plano legible
        """
        content_lines = []
        content_lines.append(f"JSON File: {file_path.name}")

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # Función recursiva para aplanar JSON
            def flatten_json(obj, prefix=""):
                lines = []
                if isinstance(obj, dict):
                    for key, value in obj.items():
                        new_prefix = f"{prefix}.{key}" if prefix else key
                        lines.extend(flatten_json(value, new_prefix))
                elif isinstance(obj, list):
                    for i, item in enumerate(obj):
                        new_prefix = f"{prefix}[{i}]" if prefix else f"[{i}]"
                        lines.extend(flatten_json(item, new_prefix))
                else:
                    lines.append(f"{prefix}: {obj}")
                return lines

            flattened = flatten_json(data)
            full_text = "\n".join(flattened[:100])  # Limitar a 100 líneas

            if len(flattened) > 100:
                full_text += f"\n... y {len(flattened) - 100} líneas más"

            # Limitar por caracteres
            if len(full_text) > max_chars:
                full_text = full_text[:max_chars] + "\n...[truncated]"

            content_lines.append(full_text)
            return "\n".join(content_lines)

        except json.JSONDecodeError as e:
            return f"Error parsing JSON file {file_path.name}: {str(e)}"
        except Exception as e:
            return f"Error reading JSON file {file_path.name}: {str(e)}"

    def _read_document(self, file_path: Path) -> Optional[str]:
        """
        Lee documento según su extensión
        """
        ext = file_path.suffix.lower()

        if ext == '.txt':
            return self._read_txt_file(file_path)
        elif ext == '.tsv':
            return self._read_tsv_file(file_path)
        elif ext == '.xml':
            return self._read_xml_file(file_path)
        elif ext == '.json':
            return self._read_json_file(file_path)
        else:
            # Silencioso para extensiones no soportadas
            return None

    def _load_all_documents(self):
        """
        Recorre data/vocab/ busca carpetas con prefijo medical_* o legal_*
        y carga todos los archivos .txt, .tsv, .xml, .json dentro de ellas
        """
        if not self.base_path.exists():
            print(f"⚠️ Directorio base no encontrado: {self.base_path}")
            return

        documents_by_domain = {'medical': [], 'legal': []}

        # Buscar carpetas con prefijo medical_* o legal_*
        for folder_path in self.base_path.iterdir():
            if not folder_path.is_dir():
                continue

            # Detectar dominio por nombre de carpeta
            domain = self._extract_domain_from_folder(folder_path)

            if domain is None:
                # Saltar carpetas sin prefijo médico/legal
                continue

            print(
                f"📁 Procesando carpeta: {folder_path.name} → dominio: {domain}")

            # Recorrer todos los archivos dentro de la carpeta
            for file_path in folder_path.rglob("*"):
                if not file_path.is_file():
                    continue

                # Verificar extensión soportada
                if file_path.suffix.lower() not in ['.txt', '.tsv', '.xml', '.json']:
                    continue

                # Leer contenido
                content = self._read_document(file_path)
                if content is None:
                    continue

                # Obtener ruta relativa desde la carpeta base
                rel_path = file_path.relative_to(folder_path)

                documents_by_domain[domain].append({
                    'content': content,
                    'metadata': {
                        'source': str(folder_path.name / rel_path) if isinstance(rel_path, Path) else f"{folder_path.name}/{rel_path}",
                        'folder': folder_path.name,
                        'filename': file_path.name,
                        'domain': domain,
                        'type': file_path.suffix[1:],  # txt, tsv, xml, json
                        'size_chars': len(content)
                    }
                })

        # Generar embeddings para cada dominio
        for domain in ['medical', 'legal']:
            docs = documents_by_domain[domain]
            store = self.stores[domain]

            for doc in docs:
                store['documents'].append(doc['content'])
                store['metadata'].append(doc['metadata'])

                try:
                    # Generar embedding con FastEmbed
                    embedding = list(self.model.embed([doc['content']]))[0]
                    store['embeddings'].append(embedding)
                except Exception as e:
                    print(
                        f"⚠️ Error generando embedding para {doc['metadata']['filename']}: {e}")
                    continue

            if docs:
                print(f"✅ Dominio '{domain}': {len(docs)} documentos cargados")
                for doc in docs[:3]:  # Mostrar primeros 3
                    print(
                        f"   📄 {doc['metadata']['source']} ({doc['metadata']['type']}, {doc['metadata']['size_chars']} chars)")
                if len(docs) > 3:
                    print(f"   ... y {len(docs) - 3} documentos más")
            else:
                print(f"⚠️ Dominio '{domain}': No se encontraron documentos")

    def reload_documents(self):
        """Recarga todos los documentos (útil si se añaden nuevos archivos)"""
        self.stores = {
            'medical': {'documents': [], 'embeddings': [], 'metadata': []},
            'legal': {'documents': [], 'embeddings': [], 'metadata': []}
        }
        self._load_all_documents()

    def search(self, query: str, domain: str, top_k: int = 5, threshold: float = 0.25) -> List[Dict[str, Any]]:
        """
        Busca documentos similares SOLO dentro del dominio especificado

        Args:
            query: Texto de consulta
            domain: 'medical' o 'legal'
            top_k: Número de resultados
            threshold: Umbral mínimo de similitud

        Returns:
            Lista de documentos relevantes con metadata
        """
        if domain not in self.stores:
            print(f"⚠️ Dominio desconocido: {domain}")
            return []

        store = self.stores[domain]

        if not store['embeddings']:
            print(f"⚠️ No hay documentos cargados para el dominio '{domain}'")
            return []

        # Generar embedding de la query
        query_embedding = list(self.model.embed([query]))[0]

        # Normalizar vectores
        query_norm = query_embedding / np.linalg.norm(query_embedding)

        # Calcular similitudes con todos los documentos del dominio
        similarities = []
        for doc_emb in store['embeddings']:
            doc_norm = doc_emb / np.linalg.norm(doc_emb)
            similarity = float(np.dot(query_norm, doc_norm))
            similarities.append(similarity)

        # Obtener top_k índices
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            if similarities[idx] >= threshold:
                results.append({
                    'content': store['documents'][idx],
                    'score': similarities[idx],
                    'metadata': store['metadata'][idx],
                    'index': idx
                })

        return results

    def format_context(self, query: str, domain: str, top_k: int = 3) -> str:
        """
        Formatea los resultados como contexto para el prompt
        """
        results = self.search(query, domain=domain, top_k=top_k)

        if not results:
            return f"⚠️ No se encontraron documentos relevantes en la base de conocimiento del dominio '{domain}'."

        context_parts = []
        for i, result in enumerate(results, 1):
            source = result['metadata'].get('source', 'desconocido')
            doc_type = result['metadata'].get('type', 'unknown')
            score = result['score']
            # Limitar por contexto del modelo
            content = result['content'][:2000]

            context_parts.append(f"""
[Documento {i}] Fuente: {source} ({doc_type}) | Relevancia: {score:.3f}
{content}
""")

        return "\n---\n".join(context_parts)

    def get_available_domains(self) -> List[str]:
        """Devuelve los dominios que tienen documentos cargados"""
        return [d for d in self.stores if self.stores[d]['documents']]

    def get_domain_stats(self) -> Dict[str, int]:
        """Devuelve estadísticas de documentos por dominio"""
        return {
            domain: len(self.stores[domain]['documents'])
            for domain in self.stores
        }


class RAGDomainAgent(GenSIEAgent):
    """
    Agente RAG que filtra contexto por dominio (medical/legal)
    Detecta dominio por el nombre de la CARPETA (medical_* o legal_*)
    Soporta documentos: .txt, .tsv, .xml, .json
    """

    def __init__(self):
        # Cliente para LLM local (LM Studio)
        self.client = OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:1234/v1"),
            api_key=os.getenv("OPENAI_API_KEY", "sk-dummy"),
            timeout=120.0
        )

        # Vector store con detección por carpeta
        self.vector_store = DomainVectorStore(base_path="data/vocab")

        # Mostrar estadísticas
        stats = self.vector_store.get_domain_stats()
        print(
            f"📚 Documentos cargados: medical={stats.get('medical', 0)}, legal={stats.get('legal', 0)}")

        # Cargar system prompt
        self.system_prompt = self._load_system_prompt()

        # ── Generation hyper-parameters ──────────────────────────────────────
        self.temperature = float(os.getenv("TEMPERATURE", "0.0"))
        # self.max_tokens = int(os.getenv("MAX_TOKENS", "4096"))
        self.top_p = float(os.getenv("TOP_P", "1.0"))
        self.frequency_penalty = float(os.getenv("FREQUENCY_PENALTY", "0.0"))
        self.presence_penalty = float(os.getenv("PRESENCE_PENALTY", "0.0"))
        self.seed = int(os.getenv("SEED", "42"))

        logger.info("RAGAgent inicializado correctamente")

    def _load_system_prompt(self) -> str:
        """Carga el system prompt desde archivo o usa default"""
        prompt_path = Path(__file__).parent / 'system_prompt_rag.md'
        if prompt_path.exists():
            with open(prompt_path, 'r', encoding='utf-8') as f:
                return f.read()

        return """
        Eres un asistente experto en extracción de información estructurada.
        Debes responder ESTRICTAMENTE en formato JSON según el esquema proporcionado.
        Usa SOLO la información del contexto proporcionado.
        Si un campo no está en el contexto, retorna null.
        """

    def _extract_domain_from_task(self, task: Task) -> str:
        """
        Extrae el dominio del task
        Busca en: task.metadata.domain
        """
        # 1. Intentar en metadata (estructura del JSON de entrada)
        if hasattr(task, 'metadata') and task.metadata:
            if isinstance(task.metadata, dict):
                domain = task.metadata.get('domain', '').lower()
                if domain in ['medical', 'legal']:
                    return domain
            elif hasattr(task.metadata, 'get'):
                domain = task.metadata.get('domain', '').lower()
                if domain in ['medical', 'legal']:
                    return domain
        
        # 4. Intentar en el input prompt (búsqueda heurística)
        prompt = task.get_input_prompt().lower()
        if 'medical' in prompt or 'medicina' in prompt or 'paciente' in prompt or 'doctor' in prompt:
            return 'medical'
        if 'legal' in prompt or 'ley' in prompt or 'derecho' in prompt or 'abogado' in prompt:
            return 'legal'
        if 'cultural' in prompt or 'película' in prompt or 'cine' in prompt or 'actor' in prompt:
            return 'cultural'

        # 5. Fallback
        print("⚠️ Dominio no especificado, usando 'medical' por defecto")
        return 'medical'
    

    def build_prompt(self, user_prompt: str, domain: str) -> str:
        """
        Construye el prompt con contexto filtrado por dominio
        """
        # 1. Recuperar contexto SOLO del dominio relevante
        context = self.vector_store.format_context(
            query=user_prompt,
            domain=domain,
            top_k=3
        )

        # 2. Construir prompt
        if "No se encontraron documentos" not in context:
            full_prompt = f"""
## DOMINIO: {domain.upper()}
## CONTEXTO (USA SOLO ESTA INFORMACIÓN)
{context}

## TAREA
{user_prompt}

## INSTRUCCIONES
- Extrae SOLO la información que aparece EXPLÍCITAMENTE en el contexto del dominio {domain}
- Si un campo no está presente en el contexto, retorna null
- No uses conocimiento externo fuera del dominio {domain}
- Responde ÚNICAMENTE con el JSON, sin texto adicional
"""
        else:
            # Fallback: sin contexto, solo el prompt original
            full_prompt = f"""
## DOMINIO: {domain.upper()}
## TAREA
{user_prompt}

## INSTRUCCIONES
- No hay documentos disponibles para el dominio {domain}
- Si no puedes extraer información confiable, retorna null en todos los campos
- Responde ÚNICAMENTE con el JSON, sin texto adicional
"""

        return full_prompt

    def run(self, task: Task, model: str) -> Dict[str, Any]:
        """
        Ejecuta la extracción con RAG filtrado por dominio
        """
        print("RAG Domain Agent iniciado...")
        # Extraer dominio del task
        domain = self._extract_domain_from_task(task)

        prompt = task.get_input_prompt()
        # Construir prompt con contexto de GloVe
        enhanced_prompt = self.build_prompt_with_context(
            user_prompt=prompt,
            top_k=5
        )
        logger.info(prompt)
        logger.info(enhanced_prompt)

        user_prompt = task.get_input_prompt()
        enhanced_prompt = self.build_prompt(user_prompt, domain)

        task_id = getattr(task, 'id', 'unknown')
        print(f"🔍 [{domain.upper()}] Procesando tarea: {task_id}")
# Serialización limpia del esquema JSON
        schema_str = json.dumps(
            task.target_schema, ensure_ascii=False, indent=2)
        # Preparamos el mensaje del sistema reemplazando las etiquetas
        full_system_prompt = self.system_prompt.replace(
            "{instruction}", task.instruction
        ).replace(
            "{schema}", schema_str
        ).replace(
            "{context}", task.input_text
        )

        # Construir los parámetros de generación
        completion_params = {
            "model": model,
            "messages": [
                # {"role": "system", "content": "You are a precise data extraction agent."}, # baseline prompt
                # prompt con context en español
                {"role": "system", "content": full_system_prompt},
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
            }
        }

        # Call OpenAI with the task's JSON schema
        response = self.client.chat.completions.create(**completion_params)

        # Parse the structured JSON response
        try:
            content = response.choices[0].message.content
            return json.loads(content)
        except (json.JSONDecodeError, AttributeError, IndexError) as e:
            # Fallback for unexpected API errors
            return {"error": f"Failed to parse model response: {str(e)}"}
