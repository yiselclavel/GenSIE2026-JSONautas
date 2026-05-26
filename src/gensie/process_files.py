#!/usr/bin/env python3
"""
Script para procesar archivos por primera vez
Ejecutar: python process_files.py
"""

import re
import sys
import gc
from pathlib import Path
import pandas as pd
from gensie.text_processor import process_file_to_text
import tiktoken
from typing import List, Dict, Any

# Añadir directorio actual al path
sys.path.insert(0, str(Path(__file__).parent))

# Configurar dispositivo
# import torch
# device = "cuda" if torch.cuda.is_available() else "cpu"
# print(f"Usando dispositivo: {device}")


class TextChunker:
    """Divide texto por TOKENS usando tiktoken
        - chunk_tokens: número de tokens por chunk (ej. 1000)
        - overlap_tokens: tokens de solapamiento entre chunks (ej. 100)
        - max_text_size: tamaño máximo de texto (en caracteres) para procesar en memoria
        - chunk_by_tokens: método principal para dividir texto en chunks de tokens        
        - chunk_by_sentences: método principal para dividir texto en chunks de oraciones
        - chunk_by_paragraphs: étodo principal para dividir texto en chunks de párafos
    """

    def __init__(self, chunk_tokens: int = 1000, overlap_tokens: int = 100, max_text_size: int = 1000000,  chunk_method: str = "tokens"):
        self.chunk_tokens = chunk_tokens
        self.overlap_tokens = overlap_tokens
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        self.max_text_size = max_text_size  # 1MB limit per chunk before tokenization
        self.chunk_method = chunk_method  # 'tokens', 'sentences', 'paragraphs'

    def chunk_by_sentences(self, text: str, max_chars: int = 0) -> List[Dict[str, Any]]: # 
        """
        Divide el texto por oraciones respetando puntuación.
        Cada chunk tiene como máximo max_chars caracteres (o chunk_tokens si no se especifica).
        """
        if not text:
            return []
        
        # Si no se especifica max_chars, usar equivalente aproximado de chunk_tokens
        if max_chars == 0:
            # Estimación: 1 token ≈ 4 caracteres
            max_chars = self.chunk_tokens * 4
        
        # Dividir por puntuación (., !, ?) seguido de espacio o salto de línea
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÜÑ])', text)
        
        chunks = []
        current_chunk = []
        current_size = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            sentence_len = len(sentence)
            
            # Si una oración es más larga que max_chars, dividirla por palabras
            if sentence_len > max_chars:
                if current_chunk:
                    chunks.append({
                        'content': ' '.join(current_chunk),
                        'token_count': self.count_tokens(' '.join(current_chunk)),
                        'chunk_method': 'sentences',
                        'chunk_index': len(chunks)
                    })
                    current_chunk = []
                    current_size = 0
                
                # Dividir oración larga en partes
                words = sentence.split()
                temp_chunk = []
                temp_size = 0
                
                for word in words:
                    word_len = len(word) + 1
                    if temp_size + word_len > max_chars and temp_chunk:
                        chunks.append({
                            'content': ' '.join(temp_chunk),
                            'token_count': self.count_tokens(' '.join(temp_chunk)),
                            'chunk_method': 'sentences',
                            'chunk_index': len(chunks)
                        })
                        temp_chunk = [word]
                        temp_size = word_len
                    else:
                        temp_chunk.append(word)
                        temp_size += word_len
                
                if temp_chunk:
                    chunks.append({
                        'content': ' '.join(temp_chunk),
                        'token_count': self.count_tokens(' '.join(temp_chunk)),
                        'chunk_method': 'sentences',
                        'chunk_index': len(chunks)
                    })
                continue
            
            # Si la oración cabe en el chunk actual
            if current_size + sentence_len + 1 <= max_chars:
                current_chunk.append(sentence)
                current_size += sentence_len + 1
            else:
                # Guardar chunk actual y empezar uno nuevo
                if current_chunk:
                    chunks.append({
                        'content': ' '.join(current_chunk),
                        'token_count': self.count_tokens(' '.join(current_chunk)),
                        'chunk_method': 'sentences',
                        'chunk_index': len(chunks)
                    })
                current_chunk = [sentence]
                current_size = sentence_len
        
        # No olvidar el último chunk
        if current_chunk:
            chunks.append({
                'content': ' '.join(current_chunk),
                'token_count': self.count_tokens(' '.join(current_chunk)),
                'chunk_method': 'sentences',
                'chunk_index': len(chunks)
            })
        
        return chunks

    def chunk_by_paragraphs(self, text: str, max_chars: int = 0) -> List[Dict[str, Any]]:
        """
        Divide el texto por párrafos respetando estructura.
        Cada chunk tiene como máximo max_chars caracteres (o chunk_tokens si no se especifica).
        """
        if not text:
            return []
        
        # Si no se especifica max_chars, usar equivalente aproximado de chunk_tokens
        if max_chars == 0:
            max_chars = self.chunk_tokens * 4
        
        # Dividir por saltos de línea dobles (párrafos)
        paragraphs = re.split(r'\n\s*\n', text)
        
        chunks = []
        current_chunk = []
        current_size = 0
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            para_len = len(para)
            
            # Si un párrafo es más largo que max_chars, dividirlo por oraciones
            if para_len > max_chars:
                if current_chunk:
                    chunks.append({
                        'content': '\n\n'.join(current_chunk),
                        'token_count': self.count_tokens('\n\n'.join(current_chunk)),
                        'chunk_method': 'paragraphs',
                        'chunk_index': len(chunks)
                    })
                    current_chunk = []
                    current_size = 0
                
                # Dividir párrafo largo usando chunk_by_sentences
                sub_chunks = self.chunk_by_sentences(para, max_chars)
                for sub_chunk in sub_chunks:
                    sub_chunk['chunk_method'] = 'paragraphs'
                    chunks.append(sub_chunk)
                continue
            
            # Si el párrafo cabe en el chunk actual
            if current_size + para_len + 2 <= max_chars:
                current_chunk.append(para)
                current_size += para_len + 2
            else:
                # Guardar chunk actual y empezar uno nuevo
                if current_chunk:
                    chunks.append({
                        'content': '\n\n'.join(current_chunk),
                        'token_count': self.count_tokens('\n\n'.join(current_chunk)),
                        'chunk_method': 'paragraphs',
                        'chunk_index': len(chunks)
                    })
                current_chunk = [para]
                current_size = para_len
        
        # El último chunk
        if current_chunk:
            chunks.append({
                'content': '\n\n'.join(current_chunk),
                'token_count': self.count_tokens('\n\n'.join(current_chunk)),
                'chunk_method': 'paragraphs',
                'chunk_index': len(chunks)
            })
        
        return chunks

    def chunk_by_tokens(self, text: str) -> List[Dict[str, Any]]:
        """
        Chunks text by tokens with memory-efficient streaming approach.
        Processes text in smaller blocks first to avoid loading entire file into memory.
        """
        if not text:
            return []

        chunks = []
        text_length = len(text)

        # For very large texts, pre-chunk by size first to reduce memory footprint
        if text_length > self.max_text_size:
            # Split by paragraphs/lines first
            lines = text.split('\n')
            current_block = []
            current_size = 0
            block_size = self.max_text_size // 2  # Use half to be safe

            for line in lines:
                line_size = len(line) + 1
                if current_size + line_size > block_size and current_block:
                    # Process accumulated block
                    block_text = '\n'.join(current_block)
                    chunks.extend(self._chunk_single_block(block_text))
                    current_block = [line]
                    current_size = line_size
                else:
                    current_block.append(line)
                    current_size += line_size

            # Process remaining block
            if current_block:
                block_text = '\n'.join(current_block)
                chunks.extend(self._chunk_single_block(block_text))
        else:
            chunks = self._chunk_single_block(text)
            
        # Add method used for metadata
        for chunk in chunks:
            chunk['chunk_method'] = 'tokens'

        return chunks

    def _chunk_single_block(self, text: str) -> List[Dict[str, Any]]:
        """Chunks a single text block by tokens."""
        if not text or not text.strip():
            return []

        try:
            tokens = self.tokenizer.encode(text)
        except Exception as e:
            print(f"   ⚠️ Error tokenizing text: {e}")
            return [{
                'content': text,
                'token_count': 0,
                'start_token': 0,
                'end_token': 0
            }]

        if len(tokens) <= self.chunk_tokens:
            return [{
                'content': text,
                'token_count': len(tokens),
                'start_token': 0,
                'end_token': len(tokens)
            }]

        chunks = []
        start = 0

        while start < len(tokens):
            end = min(start + self.chunk_tokens, len(tokens))
            chunk_tokens = tokens[start:end]

            try:
                chunk_text = self.tokenizer.decode(chunk_tokens)
            except Exception:
                # Fallback if decode fails
                chunk_text = text[max(0, start):min(len(text), end)]

            chunks.append({
                'content': chunk_text,
                'token_count': len(chunk_tokens),
                'start_token': start,
                'end_token': end
            })

            # Advance by chunk size minus overlap, but ensure we make progress
            next_start = end - self.overlap_tokens

            # Safety check: if overlap would cause infinite loop, just move forward normally
            if next_start <= start:
                start = end
            else:
                start = next_start

            # Prevent infinite loops - if we've reached near the end, break
            if len(tokens) - start < self.chunk_tokens // 2:
                break

        return chunks

    def chunk_text(self, text: str) -> List[Dict[str, Any]]:
        """
        Método principal que selecciona el método de chunking según chunk_method
        """
        if self.chunk_method == "sentences":
            return self.chunk_by_sentences(text)
        elif self.chunk_method == "paragraphs":
            return self.chunk_by_paragraphs(text)
        else:  # default: tokens
            return self.chunk_by_tokens(text)

    def count_tokens(self, text: str) -> int:
        """Cuenta los tokens de un texto"""
        try:
            return len(self.tokenizer.encode(text))
        except Exception:
            return len(text) // 4  # Estimación aproximada
        
        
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


def extract_domain_and_subdomain_from_folder(folder_path: Path) -> tuple:
    folder_name = folder_path.name.lower()

    for domain, subdomains in DOMAINS.items():
        for subdomain in subdomains:
            expected_prefix = f"{domain}_{subdomain}"
            if folder_name.startswith(expected_prefix):
                return domain, subdomain

    return None, None


def save_chunks_to_file(processed_path: Path, domain: str, subdomain: str, 
                        original_path: Path, chunks: List[Dict], chunk_method: str):
    base_name = original_path.stem
    txt_filename = f"{domain}_{subdomain}_{base_name}.txt"
    txt_path = processed_path / txt_filename

    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(f"# DOCUMENTO: {original_path.name}\n")
        f.write(f"# DOMINIO: {domain}\n")
        f.write(f"# SUBDOMINIO: {subdomain}\n")
        f.write(f"# TOTAL_CHUNKS: {len(chunks)}\n")
        f.write(f"# CHUNK_METHOD: {chunk_method}\n")
        
        if chunk_method == "tokens":
            f.write(f"# CHUNK_SIZE_TOKENS: 1000\n")
            f.write(f"# OVERLAP_TOKENS: 100\n")
        else:
            f.write(f"# CHUNK_SIZE_CHARS: ~4000\n")
        
        f.write("\n" + "="*80 + "\n\n")

        for i, chunk in enumerate(chunks):
            f.write(f"## CHUNK {i+1} (tokens: {chunk['token_count']}, method: {chunk.get('chunk_method', chunk_method)})\n")
            f.write(f"{chunk['content']}\n")
            f.write("\n" + "-"*40 + "\n\n")

    print(f"   ✅ Guardado: {txt_filename}")
    return txt_path


def process_files_by_chunking ():
    """
    Procesa archivos JSON/XML/TXT usando text_processor.py y crea chunkings según el método selecionado
    Guarda como TXT plano en _processed_txt, cada archivo original se guarda como un solo TXT
    """
    base_path = Path("data/vocab")
    processed_path = base_path / "_processed_txt"
    processed_path.mkdir(exist_ok=True)

     # Seleccionar método de chunking: 'tokens', 'sentences', o 'paragraphs'
    CHUNK_METHOD = "paragraphs"  # Cambiar según necesidad
        
    chunker = TextChunker(
        chunk_tokens=1000, 
        overlap_tokens=100,
        max_text_size=1000000,  # 1MB limit
        chunk_method=CHUNK_METHOD
    )

    print("="*60)
    print(f"PROCESANDO ARCHIVOS POR PRIMERA VEZ (método: {CHUNK_METHOD})")
    print("="*60)
    
    for folder_path in base_path.iterdir():
        if not folder_path.is_dir() or folder_path.name == "_processed_txt":
            continue

        domain, subdomain = extract_domain_and_subdomain_from_folder(
            folder_path)

        if domain is None:
            print(f"⚠️ Carpeta ignorada: {folder_path.name}")
            continue

        print(f"\n📁 Procesando: {folder_path.name} → {domain}/{subdomain}")

        for file_path in folder_path.rglob("*"):
            if not file_path.is_file():
                continue

            # Verificar si ya está procesado
            txt_filename = f"{domain}_{subdomain}_{file_path.stem}.txt"
            if (processed_path / txt_filename).exists():
                print(f"   ⏭️ Ya existe: {txt_filename}")
                continue

            # # Check file size (warn if > 2MB)
            # try:
            #     file_size = file_path.stat().st_size
            #     file_size_mb = file_size / (1024 * 1024)
            #     if file_size_mb > 2:
            #         print(f"   ⚠️ Archivo grande ({file_size_mb:.1f}MB): {file_path.name}")
            # except Exception as e:
            #     print(f"   ⚠️ No se pudo verificar tamaño: {e}")

            try:
                print(f"   📄 Procesando: {file_path.name}")
                content = process_file_to_text(file_path)

                if content is None:
                    print(f"   ⚠️ No se pudo procesar: {file_path.name}")
                    continue

                # Usar el método de chunking seleccionado
                chunks = chunker.chunk_text(content)

                if not chunks:
                    print(f"   ⚠️ Sin chunks: {file_path.name}")
                    continue

                save_chunks_to_file(processed_path, domain, subdomain, 
                                   file_path, chunks, CHUNK_METHOD)

                # Free memory after processing
                del content, chunks
                gc.collect()
            except MemoryError:
                print(f"   ❌ ERROR DE MEMORIA al procesar: {file_path.name}")
                print(f"      Archivo demasiado grande. Intenta dividir el archivo.")
                continue
            except Exception as e:
                print(f"   ❌ Error procesando {file_path.name}: {e}")
                continue

    print("\n" + "="*60)
    print("PROCESAMIENTO CON CHUNKING COMPLETADO")
    print("="*60)



def process_files_complete():
    """
    Procesa archivos JSON/XML/TXT usando text_processor.py (SIN CHUNKING)
    Guarda como TXT plano en _processed_txt, cada archivo original se guarda como un solo TXT
    """
    from gensie.text_processor import process_file_to_text
    
    base_path = Path("data/vocab")
    processed_path = base_path / "_processed_txt"
    processed_path.mkdir(exist_ok=True)

    print("="*60)
    print("PROCESANDO ARCHIVOS usando text_processor)")
    print("="*60)
    
    for folder_path in base_path.iterdir():
        if not folder_path.is_dir() or folder_path.name == "_processed_txt":
            continue

        domain, subdomain = extract_domain_and_subdomain_from_folder(folder_path)
        if domain is None:
            print(f"⚠️ Carpeta ignorada: {folder_path.name}")
            continue

        print(f"\n📁 Procesando: {folder_path.name} → {domain}/{subdomain}")

        for file_path in folder_path.rglob("*"):
            if not file_path.is_file():
                continue

            txt_filename = f"{domain}_{subdomain}_{file_path.stem}.txt"
            txt_path = processed_path / txt_filename

            if txt_path.exists():
                print(f"   ⏭️ Ya existe: {txt_filename}")
                continue

            try:
                print(f"   📄 Procesando: {file_path.name}")
                
                # Usar text_processor existente
                content = process_file_to_text(file_path)
                
                if content is None or not content.strip():
                    print(f"   ⚠️ Sin contenido: {file_path.name}")
                    continue
                
                # Guardar TXT plano
                with open(txt_path, 'w', encoding='utf-8') as f:
                    f.write(f"# DOCUMENTO: {file_path.name}\n")
                    f.write(f"# DOMINIO: {domain}\n")
                    f.write(f"# SUBDOMINIO: {subdomain}\n")
                    f.write(f"# SIN_CHUNKING: true\n")
                    f.write(f"# TOKEN_LIMIT: 1000\n")
                    f.write("\n" + "="*80 + "\n\n")
                    f.write(content)
                
                print(f"   ✅ Guardado: {txt_filename} ({len(content)} caracteres)")
                gc.collect()
                
            except Exception as e:
                print(f"   ❌ Error procesando {file_path.name}: {e}")
                continue

    print("\n" + "="*60)
    print("PROCESAMIENTO COMPLETADO")
    print("="*60)


  

if __name__ == "__main__":
    # pd.set_option('display.max_columns', None)  # Mostrar todas las columnas
    # pd.set_option('display.max_rows', None)     # Mostrar todas las filas
    # pd.set_option('display.width', None)        # Ancho ilimitado
    # pd.set_option('display.max_colwidth', None) # Mostrar contenido completo de celdas
    # df = pd.DataFrame()

    # clean books dataset
    # df = pd.read_csv("data/vocab/cultural_literature/cultural_books_1.Best_Books_Ever.csv", encoding='UTF-8', sep=',',
    #                         engine='python')
    # df.fillna(0, inplace=True)
    # df.drop(['bookId','isbn','numRatings','ratingsByStars','coverImg','bbeScore','bbeVotes'], axis=1, inplace=True)
    # print(df.shape)
    # df.to_csv('data/vocab/cultural_literature/cultural_books_Best_Books_Ever_clean.csv', index=False)
    # df_filtrado = df[df['description'] != 0]
    # print(df_filtrado.head())
    # df_filtrado = df_filtrado.head(1000)
    # print(df_filtrado.shape)
    # print(df_filtrado.iloc[-1])
    # df_filtrado.to_csv('data/vocab/cultural_literature/cultural_books_Best_Books_Ever_clean1000.csv', index=False)

    # clean movie_reviews dataset
    # df = pd.read_csv("data/vocab/cultural_movie_reviews/movie_reviews.csv", encoding='UTF-8', sep=',', engine='python')
    # print("Antes de limpiar:", df.shape)
    # print(df.isnull().sum())
    # # print(df.head())
    # df.fillna(0, inplace=True)
    # df.drop(df.columns[:2], axis=1, inplace=True)

    # before_total = len(df)
    # df.drop_duplicates(inplace=True)
    # after_total = len(df)
    # print(f"Eliminados duplicados exactos: {before_total - after_total}")

    # if 'review_text' in df.columns:
    #     before_reviews = len(df)
    #     df.drop_duplicates(subset=['review_text'], inplace=True)
    #     after_reviews = len(df)
    #     print(f"Eliminados duplicados por review_text: {before_reviews - after_reviews}")

    # print("Después de limpiar:", df.shape)
    # df.to_csv('data/vocab/cultural_movie_reviews/movie_reviews_clean.csv', index=False)

    # df_filtrado = df.copy()
    # df_filtrado = df_filtrado[df_filtrado['plot'] != 0]

    # if 'movie_name' in df_filtrado.columns:
    #     before_movie_names = len(df_filtrado)
    #     df_filtrado.drop_duplicates(subset=['movie_name'], inplace=True)
    #     after_movie_names = len(df_filtrado)
    #     print(f"Eliminados duplicados de movie_name: {before_movie_names - after_movie_names}")

    # print(df_filtrado.shape)
    # # if len(df_filtrado) > 1000:
    # #     df_filtrado = df_filtrado.head(1000)
    # # print(df_filtrado.head())
    # # print(df_filtrado.iloc[-1])
    # df_filtrado.to_csv('data/vocab/cultural_movie_reviews/movie_reviews_clean1000.csv', index=False)

    # Versión automática (sin preguntas) - Útil para ejecución programática

    # """
    #     Eliminar archivos XML que no tienen correspondencia TXT para legal_judicial domain
    # """
    # import os
    # import glob
    # ruta_txt = "data/vocab/_processed_txt"
    # ruta_xml = "data/vocab/legal_judicial"

    # # Obtener nombres base
    # txt_files = glob.glob(os.path.join(ruta_txt, "*.txt"))
    # xml_files = glob.glob(os.path.join(ruta_xml, "*.xml"))
    # casos_txt = set()

    # nombres_txt = {os.path.splitext(os.path.basename(f))[
    #     0] for f in txt_files}
    # nombres_xml = {os.path.splitext(os.path.basename(f))[
    #     0] for f in xml_files}
    
    # for f in nombres_txt:        
    #     if f.startswith("legal_judicial_"):
    #         n = f.replace("legal_judicial_", "")
    #         print(n)
    #         casos_txt.add(n)

    # print(f"📊 Estadísticas:")
    # print(f"   TXT: {len(nombres_txt)}")
    # print(f"   XML: {len(nombres_xml)}")    
    # print(f"   XML a eliminar: {len(nombres_xml)-len(casos_txt)}")
   
    # # Eliminar archivos
    # eliminados = 0
    # for nombre in nombres_xml:
    #     xml_path = os.path.join(ruta_xml, f"{nombre}.xml")
    #     if not nombre in casos_txt:        
    #         # Eliminar permanentemente
    #         os.remove(xml_path)
    #         # print(f"   🗑️  Eliminado: {nombre}.xml")
    #         eliminados += 1

    # print(f"\n✅ Procesados {eliminados} archivos.")

    # # Mostrar archivos restantes
    # xml_restantes = glob.glob(os.path.join(ruta_xml, "*.xml"))
    # print(f"\n📄 Archivos XML restantes: {len(xml_restantes)}")

    # process_files_by_chunking()
    process_files_complete()
    # print(f"Usando dispositivo: {device}")
