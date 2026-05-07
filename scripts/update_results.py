import os
import sys
import argparse
import json
import re
from datetime import datetime
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description="Update results table in README.md")
    parser.add_argument("--pipeline", required=True, help="Pipeline name")
    parser.add_argument("--model", required=True, help="Model name")
    parser.add_argument("--f1", help="Micro-F1 score (auto-detected if not provided)")
    parser.add_argument("--hardware", default="CPU:i5-10 RAM:16GB", help="Hardware info")
    parser.add_argument("--timeout", default="120", help="Timeout in seconds")
    parser.add_argument("--env", default="LM Studio", help="Environment (e.g., LM Studio, Ollama)")
    parser.add_argument("--quant", default="Q8_0", help="Quantization (e.g., Q8_0, IQ4_NL)")
    parser.add_argument("--date", default=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), help="Experiment date (YYYY-MM-DD HH:MM:SS, defaults to now)")
    parser.add_argument("--readme", default="README.md", help="Path to README.md")
    return parser.parse_args()

def get_f1_from_report(pipeline, model):
    # Try to find the report file
    # Normalize model name for filename
    model_norm = model.replace("/", "_").replace(":", "_").replace(" ", "_")
    report_path = Path(f"results/report_{pipeline}_{model_norm}.json")
    
    if not report_path.exists():
        # Try without normalization if it fails
        report_path = Path(f"results/report_{pipeline}_{model}.json")
        
    if report_path.exists():
        try:
            with open(report_path, "r") as f:
                data = json.load(f)
                return data.get("metrics", {}).get("f1", "")
        except Exception as e:
            print(f"[*] Error reading report: {e}")
    return ""

def update_readme(args):
    readme_path = Path(args.readme)
    if not readme_path.exists():
        print(f"[!] {args.readme} not found.")
        return

    f1 = args.f1 if args.f1 is not None else get_f1_from_report(args.pipeline, args.model)
    
    with open(readme_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    table_start = -1
    table_end = -1
    
    # Find the Measures section
    measures_found = False
    for i, line in enumerate(lines):
        if "### Measures" in line:
            measures_found = True
            continue
        
        if measures_found and "|" in line and "---" not in line and table_start == -1:
            # Check if this is the header or separator
            if i + 1 < len(lines) and "---" in lines[i+1]:
                table_start = i
                continue
        
        if table_start != -1 and "|" not in line:
            table_end = i
            break
    
    if table_start == -1:
        print("[!] Measures table not found in README.md")
        return

    if table_end == -1:
        table_end = len(lines)

    # Parse table rows
    header = lines[table_start].strip()
    separator = lines[table_start + 1].strip()
    rows = lines[table_start + 2 : table_end]
    
    # Clean up empty lines at the end of rows
    while rows and not rows[-1].strip():
        rows.pop()
        table_end -= 1

    # Columns: | Pipelines | Model | Micro-F1 | Hardware | Timeout | Environment | Quantization | Date |
    # Increased width for date column to accommodate HH:MM:SS (approx 19 chars)
    new_row = f"| {args.pipeline:<10} | {args.model:<14} | {str(f1):<8} | {args.hardware:<21} | {args.timeout:<7} | {args.env:<10} | {args.quant:<12} | {args.date:<19} |"
    
    updated = False
    for i, row in enumerate(rows):
        cols = [c.strip() for c in row.split("|") if c.strip()]
        if len(cols) >= 2:
            # Match pipeline and model (case insensitive-ish)
            if cols[0].lower() == args.pipeline.lower() and cols[1].lower() == args.model.lower():
                rows[i] = new_row + "\n"
                updated = True
                break
    
    if not updated:
        rows.append(new_row + "\n")

    # Reconstruct README
    new_lines = lines[:table_start + 2] + rows + lines[table_end:]
    
    with open(readme_path, "w", encoding="utf-8") as f:
        f.writelines(new_lines)
    
    print(f"[*] README.md updated with results for {args.pipeline} / {args.model}")
    
    # Print summary table to stdout
    print("\nSummary of Results:")
    print("-" * 125)
    print(f"{'Pipeline':<15} | {'Model':<20} | {'F1':<10} | {'Environment':<15} | {'Date':<20}")
    print("-" * 125)
    print(f"{args.pipeline:<15} | {args.model:<20} | {str(f1):<10} | {args.env:<15} | {args.date:<20}")
    print("-" * 125)

if __name__ == "__main__":
    args = parse_args()
    update_readme(args)
