#!/usr/bin/env python3
"""
Debug the actual process_files flow
"""

import sys
from pathlib import Path
import time
sys.path.insert(0, str(Path(__file__).parent))

from src.gensie.text_processor import process_file_to_text
from src.gensie.process_files import TextChunker

csv_file = Path("data/vocab/cultural_literature/cultural_books_Best_Books_Ever_clean1000.csv")

print(f"Testing: {csv_file}")
print(f"File size: {csv_file.stat().st_size / (1024*1024):.2f} MB\n")

# Step 1: Process file to text
print("1️⃣ Processing file to text...")
start = time.time()
content = process_file_to_text(csv_file)
process_time = time.time() - start
print(f"   ✅ Done in {process_time:.2f}s")
print(f"   Content length: {len(content)} chars")

# Step 2: Chunk by tokens
print("\n2️⃣ Chunking by tokens...")
chunker = TextChunker(chunk_tokens=1000, overlap_tokens=100, max_text_size=1000000)
start = time.time()
chunks = chunker.chunk_by_tokens(content)
chunk_time = time.time() - start
print(f"   ✅ Done in {chunk_time:.2f}s")
print(f"   Created {len(chunks)} chunks")
print(f"   First chunk size: {len(chunks[0]['content']) if chunks else 0} chars")

# Step 3: Save chunks
print("\n3️⃣ Saving chunks to file...")
processed_path = Path("data/vocab/_test_output")
processed_path.mkdir(exist_ok=True)

txt_filename = f"test_{csv_file.stem}.txt"
txt_path = processed_path / txt_filename

start = time.time()
with open(txt_path, 'w', encoding='utf-8') as f:
    f.write(f"# DOCUMENTO: {csv_file.name}\n")
    f.write(f"# DOMINIO: test\n")
    f.write(f"# SUBDOMINIO: test\n")
    f.write(f"# TOTAL_CHUNKS: {len(chunks)}\n")
    f.write("\n" + "="*80 + "\n\n")
    
    for i, chunk in enumerate(chunks):
        f.write(f"## CHUNK {i+1} (tokens: {chunk['token_count']})\n")
        f.write(f"{chunk['content']}\n")
        f.write("\n" + "-"*40 + "\n\n")
        
        if (i + 1) % 50 == 0:
            elapsed = time.time() - start
            print(f"   Written {i+1} chunks in {elapsed:.2f}s")

save_time = time.time() - start
print(f"   ✅ Done in {save_time:.2f}s")
print(f"   File size: {txt_path.stat().st_size / (1024*1024):.2f} MB")

print("\n✅ TOTAL TIME: {:.2f}s".format(process_time + chunk_time + save_time))
