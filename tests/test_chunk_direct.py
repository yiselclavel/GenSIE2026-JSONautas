#!/usr/bin/env python3
"""
Direct test of chunk_by_tokens
"""

import sys
from pathlib import Path
import time
sys.path.insert(0, str(Path(__file__).parent))

from src.gensie.text_processor import read_file_as_plain_text
from src.gensie.process_files import TextChunker

csv_file = Path("data/vocab/cultural_literature/cultural_books_Best_Books_Ever_clean1000.csv")
content = read_file_as_plain_text(csv_file)

print(f"Content: {len(content)} chars ({len(content)/(1024*1024):.2f} MB)")
print(f"Max text size: 1000000 bytes")
print(f"Will be split because {len(content)} > 1000000: {len(content) > 1000000}")

chunker = TextChunker(chunk_tokens=1000, overlap_tokens=100, max_text_size=1000000)

print("\nCalling chunk_by_tokens()...")
start = time.time()

# Add some instrumentation
print("Before split")
lines = content.split('\n')
print(f"After split: {len(lines)} lines")

# Manually do what chunk_by_tokens does
max_text_size = 1000000
block_size = max_text_size // 2
current_block = []
current_size = 0
block_num = 0

for i, line in enumerate(lines):
    line_size = len(line) + 1
    if current_size + line_size > block_size and current_block:
        block_num += 1
        block_text = '\n'.join(current_block)
        print(f"Block {block_num}: {len(current_block)} lines, {len(block_text)} chars, will process...")
        
        block_start = time.time()
        try:
            block_chunks = chunker._chunk_single_block(block_text)
            block_elapsed = time.time() - block_start
            print(f"   ✅ Processed in {block_elapsed:.2f}s, created {len(block_chunks)} chunks")
        except Exception as e:
            print(f"   ❌ Error: {e}")
        
        current_block = [line]
        current_size = line_size
    else:
        current_block.append(line)
        current_size += line_size

# Final block
if current_block:
    block_num += 1
    block_text = '\n'.join(current_block)
    print(f"Block {block_num}: {len(current_block)} lines, {len(block_text)} chars, will process...")
    
    block_start = time.time()
    try:
        block_chunks = chunker._chunk_single_block(block_text)
        block_elapsed = time.time() - block_start
        print(f"   ✅ Processed in {block_elapsed:.2f}s, created {len(block_chunks)} chunks")
    except Exception as e:
        print(f"   ❌ Error: {e}")

total_time = time.time() - start
print(f"\nTotal time: {total_time:.2f}s")
