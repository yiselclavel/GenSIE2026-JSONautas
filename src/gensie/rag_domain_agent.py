from gensie.agent import GenSIEAgent
from typing import List, Dict, Any, Optional
from fastembed import TextEmbedding
from dotenv import load_dotenv
from gensie.task import Task
from gensie.agent import GenSIEAgent
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity
# from scipy import spatial
import numpy as np
import json
import xml.etree.ElementTree as ET
import os
import logging
from pathlib import Path
import re
print(" rag_domain_agent.py se está ejecutando", flush=True)


# Configurar logging
load_dotenv(override=True)
logger = logging.getLogger("gensie")
# logger.setLevel(logging.INFO)


load_dotenv(override=True)


class DomainVectorStore:
    """
    Vector store que detecta dominio por prefijo del nombre de la CARPETA (medical_* o legal_*)
    Busca recursivamente dentro de data/vocab/
    """

    def __init__(self, base_path: str = "data/vocab", model_name: str = "BAAI/bge-small-en-v1.5"):
        self.base_path = Path(base_path)
        self.model = TextEmbedding(model_name=model_name)
        self.processed_path = self.base_path / \
            "_processed_txt"  # Carpeta para TXT procesados
        self.processed_path.mkdir(exist_ok=True)

        # Diccionario de stores por dominio
        self.stores: Dict[str, Dict] = {
            'medical': {'documents': [], 'embeddings': [], 'metadata': []},
            'legal': {'documents': [], 'embeddings': [], 'metadata': []}
        }

        # Cargar todos los documentos organizados por carpeta
        self._load_all_documents()

    def _clean_text(self, text: str) -> str:
        """
        Limpia el texto: elimina espacios redundantes pero MANTIENE los saltos de línea.
        Convierte múltiples espacios en uno solo, pero preserva la estructura de filas.
        """
        if not text:
            return ""

        lines = text.split('\n')
        cleaned_lines = []

        for line in lines:
            # Eliminar espacios múltiples dentro de la línea
            cleaned_line = re.sub(r'[ \t]+', ' ', line)
            # Eliminar espacios al inicio y final de la línea
            cleaned_line = cleaned_line.strip()
            # Solo añadir líneas no vacías
            if cleaned_line:
                cleaned_lines.append(cleaned_line)

        # Unir con saltos de línea originales
        return '\n'.join(cleaned_lines)

    def _is_empty_value(self, value: Any) -> bool:
        """Verifica si un valor es nulo o vacío"""
        if value is None:
            return True
        if isinstance(value, str) and not value.strip():
            return True
        if isinstance(value, (list, dict)) and not value:
            return True
        return False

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

    def _extract_text_from_json(self, data: Any, depth: int = 0, max_depth: int = 10) -> str:
        """Extrae texto de JSON, eliminando nulls, vacíos y manteniendo estructura"""
        if depth > max_depth:
            return ""

        if isinstance(data, dict):
            text_parts = []
            for key, value in data.items():
                if self._is_empty_value(value):
                    continue
                extracted = self._extract_text_from_json(
                    value, depth + 1, max_depth)
                if extracted and extracted.strip():
                    text_parts.append(extracted)
            return "\n".join(text_parts)  # ← CAMBIADO: usar saltos de línea

        elif isinstance(data, list):
            text_parts = []
            for item in data:
                if self._is_empty_value(item):
                    continue
                extracted = self._extract_text_from_json(
                    item, depth + 1, max_depth)
                if extracted and extracted.strip():
                    text_parts.append(extracted)
            return "\n".join(text_parts)  # ← CAMBIADO: usar saltos de línea

        else:
            text = str(data).strip() if data else ""
            return self._clean_text(text) if text else ""

    def _extract_text_from_xml(self, element) -> str:
        """Extrae TODO el texto de un elemento XML y sus hijos"""
        text_parts = []

        if element.text and element.text.strip():
            text_parts.append(element.text.strip())

        for child in element:
            child_text = self._extract_all_text_from_element(child)
            if child_text:
                text_parts.append(child_text)

        if element.tail and element.tail.strip():
            text_parts.append(element.tail.strip())

        return "\n".join(text_parts)
    # def _read_xml_file(self, file_path: Path, max_chars: int = 4000) -> str:
    #     """Lee archivo XML como texto y extraer contenido entre etiquetas"""
    #     content_lines = []
    #     content_lines.append(f"XML File: {file_path.name}")

    #     try:
    #         with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
    #             raw_content = f.read()
    #     except UnicodeDecodeError:
    #         # Si falla UTF-8, intentar con latin-1
    #         with open(file_path, 'r', encoding='latin-1') as f:
    #             raw_content = f.read()

    #         # Extraer texto entre etiquetas (simple pero efectivo)
    #         import re
    #         # Eliminar declaraciones XML
    #         raw_content = re.sub(r'<\?xml[^?]*\?>', '', raw_content)
    #         # Reemplazar etiquetas mal formadas "tag "id=valor" → tag id="valor"
    #         raw_content = re.sub(r'<(\w+)\s+"([^"]+)"', r'<\1 \2', raw_content)
    #         # Extraer texto entre etiquetas
    #         text_parts = re.findall(r'>([^<]+)<', raw_content)
    #         # Limpiar y filtrar texto vacío
    #         text_parts = [t.strip() for t in text_parts if t.strip()]

    #         full_text = "\n".join(text_parts[:200])  # Limitar líneas
    #         if len(full_text) > max_chars:
    #             full_text = full_text[:max_chars] + "\n...[truncated]"

    #         content_lines.append(full_text)
    #         return "\n".join(content_lines)

    #     except Exception as e:
    #         return f"Error reading XML file {file_path.name}: {str(e)}"

    def _parse_json_to_txt(self, json_path: Path, txt_path: Path) -> Optional[str]:
        """Parsea JSON, limpia contenido nulo/vacío y guarda como TXT"""
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            extracted_text = self._extract_text_from_json(data)

            if not extracted_text or not extracted_text.strip():
                print(f"⚠️ JSON vacío después de limpiar: {json_path.name}")
                return None

            # Limpieza final
            cleaned_text = self._clean_text(extracted_text)

            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write(cleaned_text)

            return cleaned_text

        except Exception as e:
            print(f"❌ Error parseando JSON {json_path.name}: {e}")
            return None

    def _parse_xml_to_txt(self, xml_path: Path, txt_path: Path) -> Optional[str]:
        """Parsea XML, extrae todo el texto, elimina etiquetas y atributos mal formados"""
        try:
            # Intentar leer con diferentes codificaciones
            raw_content = None
            encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'windows-1252', 'cp1252']
            
            for encoding in encodings:
                try:
                    with open(xml_path, 'r', encoding=encoding) as f:
                        raw_content = f.read()
                    print(f"✅ Archivo {xml_path.name} leído con codificación: {encoding}")
                    break
                except UnicodeDecodeError:
                    continue
            
            if raw_content is None:
                # Último intento: ignorar errores
                with open(xml_path, 'r', encoding='utf-8', errors='ignore') as f:
                    raw_content = f.read()
                print(f"⚠️ Archivo {xml_path.name} leído con utf-8 ignorando errores")

            # PASO 1: Limpiar etiquetas mal formadas como <tag "id=c0">
            # Convertir <tag "id=c0"> a <tag id="c0">
            raw_content = re.sub(r'<(\w+)\s+"([^"]+)"', r'<\1 \2', raw_content)

            # PASO 2: Limpiar etiquetas de cierre mal formadas como </tag "id=c0">
            raw_content = re.sub(r'</(\w+)\s+"[^"]+"', r'</\1', raw_content)

            # PASO 3: Eliminar etiquetas auto-cierre mal formadas <tag "id=c0"/
            raw_content = re.sub(r'<(\w+)\s+"[^"]+"/', r'<\1', raw_content)

            # PASO 4: Eliminar cualquier atributo que haya quedado suelto
            # Ejemplo: eliminar "id=c0" que no está dentro de etiquetas
            raw_content = re.sub(r'"id=c\d+"', '', raw_content)

            # PASO 5: Eliminar declaraciones XML
            raw_content = re.sub(r'<\?xml[^?]*\?>', '', raw_content)

            # PASO 6: Eliminar TODAS las etiquetas XML, conservando el texto entre ellas
            # Reemplazar etiquetas por espacio para no pegar palabras
            extracted_text = re.sub(r'<[^>]+>', ' ', raw_content)

            # PASO 7: Limpiar espacios múltiples (pero mantener saltos de línea)
            lines = extracted_text.split('\n')
            cleaned_lines = []
            for line in lines:
                # Eliminar espacios múltiples dentro de la línea
                cleaned_line = re.sub(r'[ \t]+', ' ', line)
                # Eliminar espacios al inicio y final
                cleaned_line = cleaned_line.strip()
                # Eliminar líneas que solo contienen números de id sueltos
                if cleaned_line and not re.match(r'^"?id=c\d+"?$', cleaned_line):
                    cleaned_lines.append(cleaned_line)

            extracted_text = '\n'.join(cleaned_lines)

            if not extracted_text or not extracted_text.strip():
                print(f"⚠️ XML vacío después de limpiar: {xml_path.name}")
                return None

            # Limpieza final
            cleaned_text = self._clean_text(extracted_text)

            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write(cleaned_text)

            return cleaned_text

        except Exception as e:
            print(f"❌ Error parseando XML {xml_path.name}: {e}")
            return None

    def _process_file_to_txt(self, file_path: Path) -> Optional[str]:
        """Convierte cualquier archivo a TXT limpio (sin espacios redundantes, sin vacíos)"""
        txt_filename = file_path.stem + ".txt"
        txt_path = self.processed_path / txt_filename

        # Si ya existe el TXT procesado, leerlo directamente
        if txt_path.exists():
            with open(txt_path, 'r', encoding='utf-8') as f:
                content = f.read()
                return content if content.strip() else None

        ext = file_path.suffix.lower()
        content = None

        if ext == '.json':
            content = self._parse_json_to_txt(file_path, txt_path)
        elif ext == '.xml':
            content = self._parse_xml_to_txt(file_path, txt_path)
        elif ext == '.txt':
            # TXT se limpia y guarda
            with open(file_path, 'r', encoding='utf-8') as f:
                raw_content = f.read()
            if raw_content and raw_content.strip():
                content = self._clean_text(raw_content)
                if content:
                    with open(txt_path, 'w', encoding='utf-8') as f:
                        f.write(content)
            else:
                return None
        else:
            return None

        return content if content and content.strip() else None

    def _read_file_as_plain_text(self, file_path: Path) -> str:
        """Lee CUALQUIER archivo como texto plano """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            # Si falla UTF-8, intentar con latin-1
            with open(file_path, 'r', encoding='latin-1') as f:
                return f.read()
        except Exception as e:
            return f"Error reading file {file_path.name}: {str(e)}"

    def _load_all_documents(self):
        """
        Recorre data/vocab/ busca carpetas con prefijo medical_* o legal_*
        y carga todos los archivos dentro de ellas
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

                # Procesar archivo a TXT limpio
                content = self._process_file_to_txt(file_path)
                if content is None:
                    continue
                # Leer contenido
                # content = self._read_file_as_plain_text(file_path)
                # if content is None:
                #     continue

                # Obtener ruta relativa desde la carpeta base
                rel_path = file_path.relative_to(folder_path)

                documents_by_domain[domain].append({
                    'content': content,
                    'metadata': {
                        'source': str(rel_path),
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
                # for doc in docs[:3]:  # Mostrar primeros 3
                #     print(
                #         f"   📄 {doc['metadata']['source']} ({doc['metadata']['type']}, {doc['metadata']['size_chars']} chars)")
                # if len(docs) > 3:
                #     print(f"   ... y {len(docs) - 3} documentos más")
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

        # Calcular similitud coseno con todos los documentos del dominio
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
            source = result['metadata'].get('source', 'unknown')
            doc_type = result['metadata'].get('type', 'unknown')
            score = result['score']
            # Limitar caracteres por documento
            content = result['content'][:500]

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

        logger.info("RAGDomainAgent inicializado correctamente")

    def _load_system_prompt(self) -> str:
        """Carga el system prompt desde archivo o usa default"""
        prompt_path = Path(__file__).parent / 'system_prompt_rag.md'
        if prompt_path.exists():
            with open(prompt_path, 'r', encoding='utf-8') as f:
                return f.read()
        return ""

    def _extract_domain_from_task(self, task: Task) -> str:
        """
        Extrae el dominio del task
        Busca en: task.metadata['domain']
        """
        # 1. Intentar en metadata (estructura del JSON de entrada)
        if hasattr(task, 'metadata') and task.metadata:
            domain = task.metadata['domain']
            return domain
            if isinstance(task.metadata, dict):
                domain = task.metadata.get('domain', '').lower()
                if domain in ['medical', 'legal']:
                    return domain

        # 2. Intentar en task.id
        prompt = task.get_input_prompt().lower()
        if 'medical' in task.id:
            return 'medical'
        if 'legal' in task.id:
            return 'legal'
        if 'cultural' in task.id:
            return 'cultural'
        if 'technical' in task.id:
            return 'technical'
        # 3. Fallback
        print("⚠️ Dominio no especificado, usando 'general' por defecto")
        return 'general'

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
            print("Contexto añadido...")
            full_prompt = f"""
## DOMINIO: {domain.upper()}
## CONTEXTO
{context}
## TAREA
{user_prompt}
"""
        else:
            # Fallback: sin contexto, solo el prompt original
            print("Sin contexto.")
            full_prompt = f"""
## DOMINIO: {domain.upper()}
## TAREA
{user_prompt}
"""
        return full_prompt

    def run(self, task: Task, model: str) -> Dict[str, Any]:
        """
        Ejecuta la extracción con RAG filtrado por dominio
        """
        print("RAG Domain Agent iniciado...")

        # Extraer dominio del task
        domain = self._extract_domain_from_task(task)
        task_id = getattr(task, 'id', 'unknown')
        print(f"🔍 [{domain.upper()}] Procesando tarea: {task_id}")

        user_prompt = task.get_input_prompt()
        enhanced_prompt = self.build_prompt(user_prompt, domain)
        # print(user_prompt)
        # print(enhanced_prompt)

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
