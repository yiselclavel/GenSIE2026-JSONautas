"""
Módulo independiente para procesamiento de texto (parseo y limpieza)
"""

import re
import json
import xml.etree.ElementTree as ET
from typing import Any, Optional
from pathlib import Path


def clean_text(text: str) -> str:
    """
    Limpia el texto: elimina espacios redundantes pero MANTIENE los saltos de línea.
    """
    if not text:
        return ""
    
    lines = text.split('\n')
    cleaned_lines = []
    
    for line in lines:
        cleaned_line = re.sub(r'[ \t]+', ' ', line)
        cleaned_line = cleaned_line.strip()
        if cleaned_line:
            cleaned_lines.append(cleaned_line)
    
    return '\n'.join(cleaned_lines)


def is_empty_value(value: Any) -> bool:
    """Verifica si un valor es nulo o vacío"""
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    if isinstance(value, (list, dict)) and not value:
        return True
    return False


def extract_text_from_json(data: Any, depth: int = 0, max_depth: int = 10) -> str:
    """Extrae texto de JSON, eliminando nulls, vacíos y manteniendo estructura"""
    if depth > max_depth:
        return ""
    
    if isinstance(data, dict):
        text_parts = []
        for key, value in data.items():
            if is_empty_value(value):
                continue
            extracted = extract_text_from_json(value, depth + 1, max_depth)
            if extracted and extracted.strip():
                text_parts.append(extracted)
        return "\n".join(text_parts)
    
    elif isinstance(data, list):
        text_parts = []
        for item in data:
            if is_empty_value(item):
                continue
            extracted = extract_text_from_json(item, depth + 1, max_depth)
            if extracted and extracted.strip():
                text_parts.append(extracted)
        return "\n".join(text_parts)
    
    else:
        text = str(data).strip() if data else ""
        return clean_text(text) if text else ""


def parse_json_to_text(json_path: Path) -> Optional[str]:
    """Parsea JSON y devuelve texto limpio"""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        extracted_text = extract_text_from_json(data)
        
        if not extracted_text or not extracted_text.strip():
            print(f"⚠️ JSON vacío después de limpiar: {json_path.name}")
            return None
        
        return clean_text(extracted_text)
        
    except Exception as e:
        print(f"❌ Error parseando JSON {json_path.name}: {e}")
        return None


def parse_xml_to_text(xml_path: Path) -> Optional[str]:
    """Parsea XML y devuelve texto limpio"""
    try:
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
            with open(xml_path, 'r', encoding='utf-8', errors='ignore') as f:
                raw_content = f.read()
            print(f"⚠️ Archivo {xml_path.name} leído con utf-8 ignorando errores")
        
        # Limpiar etiquetas mal formadas
        raw_content = re.sub(r'<(\w+)\s+"([^"]+)"', r'<\1 \2', raw_content)
        raw_content = re.sub(r'</(\w+)\s+"[^"]+"', r'</\1', raw_content)
        raw_content = re.sub(r'<(\w+)\s+"[^"]+"/', r'<\1', raw_content)
        raw_content = re.sub(r'"id=c\d+"', '', raw_content)
        raw_content = re.sub(r'<\?xml[^?]*\?>', '', raw_content)
        
        extracted_text = re.sub(r'<[^>]+>', ' ', raw_content)
        
        lines = extracted_text.split('\n')
        cleaned_lines = []
        for line in lines:
            cleaned_line = re.sub(r'[ \t]+', ' ', line)
            cleaned_line = cleaned_line.strip()
            if cleaned_line and not re.match(r'^"?id=c\d+"?$', cleaned_line):
                cleaned_lines.append(cleaned_line)
        
        extracted_text = '\n'.join(cleaned_lines)
        
        if not extracted_text or not extracted_text.strip():
            print(f"⚠️ XML vacío después de limpiar: {xml_path.name}")
            return None
        
        return clean_text(extracted_text)
        
    except Exception as e:
        print(f"❌ Error parseando XML {xml_path.name}: {e}")
        return None


def read_file_as_plain_text(file_path: Path) -> Optional[str]:
    """Lee cualquier archivo como texto plano"""
    try:
        raw_content = None
        encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'windows-1252', 'cp1252']
        
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    raw_content = f.read()
                break
            except UnicodeDecodeError:
                continue
        
        if raw_content is None:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                raw_content = f.read()
        
        if not raw_content or not raw_content.strip():
            return None
        
        return clean_text(raw_content)
        
    except Exception as e:
        print(f"❌ Error leyendo archivo {file_path.name}: {e}")
        return None


def process_file_to_text(file_path: Path) -> Optional[str]:
    """
    Convierte cualquier archivo a texto plano limpio.
    - JSON: parsea y extrae texto
    - XML: parsea y extrae texto
    - Cualquier otro: lee como texto plano
    """
    ext = file_path.suffix.lower()
    
    if ext == '.json':
        return parse_json_to_text(file_path)
    elif ext == '.xml':
        return parse_xml_to_text(file_path)
    else:
        return read_file_as_plain_text(file_path)