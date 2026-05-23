#!/usr/bin/env python3
"""
Diagnostic script to test CSV processing performance
"""

import sys
from pathlib import Path
import time
import tiktoken
sys.path.insert(0, str(Path(__file__).parent))

from src.gensie.text_processor import read_file_as_plain_text

csv_file = Path("data/vocab/cultural_literature/cultural_books_Best_Books_Ever_clean1000.csv")

print(f"Testing file: {csv_file}")
print(f"File size: {csv_file.stat().st_size / (1024*1024):.2f} MB")

# Step 1: Read file
print("\n1️⃣ Reading file...")
start = time.time()
content = read_file_as_plain_text(csv_file)
read_time = time.time() - start
print(f"   ✅ Read in {read_time:.2f}s")
print(f"   Content length: {len(content)} chars")
print(f"   First 200 chars: {content[:200]}")

# Step 2: Tokenize
print("\n2️⃣ Tokenizing...")
tokenizer = tiktoken.get_encoding("cl100k_base")
start = time.time()

# Try smaller chunks first
chunk_size = 100000  # 100KB chunks
total_tokens = 0
chunks_processed = 0

for i in range(0, len(content), chunk_size):
    chunk = content[i:i+chunk_size]
    try:
        tokens = tokenizer.encode(chunk)
        total_tokens += len(tokens)
        chunks_processed += 1
        elapsed = time.time() - start
        print(f"   Chunk {chunks_processed}: {len(tokens)} tokens, elapsed: {elapsed:.2f}s")
    except Exception as e:
        print(f"   ❌ Error tokenizing chunk {chunks_processed}: {e}")
        break

tokenize_time = time.time() - start
print(f"   ✅ Tokenized {chunks_processed} chunks in {tokenize_time:.2f}s")
print(f"   Total tokens: {total_tokens}")
print(f"   Avg tokens per 100KB: {total_tokens // max(1, chunks_processed)}")
