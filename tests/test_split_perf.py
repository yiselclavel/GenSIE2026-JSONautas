#!/usr/bin/env python3
"""
Profile the line splitting
"""

import sys
from pathlib import Path
import time
sys.path.insert(0, str(Path(__file__).parent))

from src.gensie.text_processor import read_file_as_plain_text

csv_file = Path("data/vocab/cultural_literature/cultural_books_Best_Books_Ever_clean1000.csv")
content = read_file_as_plain_text(csv_file)

print(f"Content length: {len(content)} chars")
print(f"Content size: {len(content) / (1024*1024):.2f} MB")

# Test split
print("\n1️⃣ Splitting by lines...")
start = time.time()
lines = content.split('\n')
split_time = time.time() - start
print(f"   ✅ Done in {split_time:.3f}s")
print(f"   Lines: {len(lines)}")
print(f"   First line: {lines[0][:100]}")
print(f"   Last line: {lines[-1][:100] if lines[-1] else '(empty)'}")

# Test line accumulation
print("\n2️⃣ Accumulating lines into blocks...")
max_text_size = 1000000
block_size = max_text_size // 2

start = time.time()
current_block = []
current_size = 0
block_count = 0

for i, line in enumerate(lines):
    line_size = len(line) + 1
    if current_size + line_size > block_size and current_block:
        block_text = '\n'.join(current_block)
        block_count += 1
        if block_count <= 3:
            print(f"   Block {block_count}: {len(current_block)} lines, {len(block_text)} chars")
        current_block = [line]
        current_size = line_size
    else:
        current_block.append(line)
        current_size += line_size

# Final block
if current_block:
    block_count += 1
    block_text = '\n'.join(current_block)
    print(f"   Block {block_count}: {len(current_block)} lines, {len(block_text)} chars")

accum_time = time.time() - start
print(f"   ✅ Done in {accum_time:.3f}s")
print(f"   Total blocks: {block_count}")
