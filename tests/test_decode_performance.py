#!/usr/bin/env python3
"""
Profile the _chunk_single_block method
"""

import sys
from pathlib import Path
import time
import tiktoken
sys.path.insert(0, str(Path(__file__).parent))

from src.gensie.text_processor import read_file_as_plain_text

csv_file = Path("data/vocab/cultural_literature/cultural_books_Best_Books_Ever_clean1000.csv")
content = read_file_as_plain_text(csv_file)

tokenizer = tiktoken.get_encoding("cl100k_base")

print("Testing decode() performance on full tokenized text...")
print(f"Text length: {len(content)} chars")

# Encode full text
print("\n1️⃣ Encoding...")
start = time.time()
tokens = tokenizer.encode(content)
encode_time = time.time() - start
print(f"   ✅ {len(tokens)} tokens encoded in {encode_time:.2f}s")

# Simulate decode loop with 1000-token chunks and 100-token overlap
print("\n2️⃣ Simulating decode() loop (1000-token chunks, 100-token overlap)...")
start = time.time()
chunk_tokens = 1000
overlap_tokens = 100
chunks_created = 0
decode_time_total = 0

pos = 0
while pos < len(tokens):
    end = min(pos + chunk_tokens, len(tokens))
    chunk_token_list = tokens[pos:end]
    
    decode_start = time.time()
    chunk_text = tokenizer.decode(chunk_token_list)
    decode_time_total += time.time() - decode_start
    
    chunks_created += 1
    if chunks_created <= 5 or chunks_created % 50 == 0:
        elapsed_so_far = time.time() - start
        print(f"   Chunk {chunks_created}: {len(chunk_token_list)} tokens -> {len(chunk_text)} chars, elapsed: {elapsed_so_far:.2f}s")
    
    pos = end - overlap_tokens
    
    # Safety check
    if chunks_created > 1000:
        print("   ⚠️ Too many chunks, stopping simulation")
        break

total_time = time.time() - start
print(f"\n   ✅ Created {chunks_created} chunks in {total_time:.2f}s")
print(f"   Decode time: {decode_time_total:.2f}s ({100*decode_time_total/total_time:.1f}%)")
print(f"   Avg decode per chunk: {decode_time_total/chunks_created*1000:.2f}ms")
