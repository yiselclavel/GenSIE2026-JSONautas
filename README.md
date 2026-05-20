# GenSIE2026-JSONautas

Participation in GenSIE 2026.

[![License: Apache 2.0](https://img.shields.io/badge/Licencia-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)
[![Docker](https://img.shields.io/badge/docker-ready-blue.svg)](./Dockerfile)

**GenSIE (General-purpose Schema-guided Information Extraction)** is a shared task at [IberLEF 2026](https://sites.google.com/view/iberlef-2026). See the official repository here: <https://github.com/gia-uh/gensie>.

## Technical setup

### Installation

It's recommend using [**uv**](https://github.com/astral-sh/uv) for fast dependency management:

```bash
git clone https://github.com/yiselclavel/GenSIE2026-JSONautas.git # Clone this repository.
pip install -e .  # Install the repo as lib.
uv sync --group dev  # 76 packages
```

Or you can use Docker: Use the provided `Dockerfile` and `docker-compose.yml`.

```bash
docker compose up --build
```

### Configuration

Create a `.env` file from the example:

```bash
cp .env
```

### Serving your Agent

Start the FastAPI server:
```bash
uv run gensie serve --port 8000
```

### Local LLM Setup

If you want to run models locally (Ollama or LM Studio), we provide a setup script that automates the installation and configuration:

```bash
python scripts/setup_llm.py
```

This script will:
- Check if **Ollama** or **LM Studio** are installed (and offer to install them).
- Allow you to download optimized models: **Llama 3.2 (1B/3B/8B)**, **Salamandra 7b**, or **Qwen 3 14b**.
- Automatically update your `.env` with the correct `OPENAI_BASE_URL`, `OPENAI_API_KEY`, and `LLM_MODEL`.

### Running Benchmarks

Evaluate your agent against the 40 starter instances:

```bash
uv run gensie eval --data data/starter/ --url http://localhost:8000 --pipeline baseline --model meta-llama-3.1-8b-instruct

# or, inside gensie venv:

gensie eval --data data/starter/ --url http://localhost:8000 --pipeline baseline --model meta-llama-3.1-8b-instruct

```

For execute own .env files you can use with uv:

 ```bash
 uv run --env-file .env gensie eval --data data/starter/ --url http://localhost:8000 --pipeline baseline --model Qwen/Qwen3-14B
 ```

Check [EVALUATION_INSTRUCTION.md](EVALUATION_INSTRUCTION.md) for running experiments with differents scripts for Ollama and LM Studio using .env and .venv. 

### Measures

| Pipelines  | Model          | Micro-F1 | Hardware              | Timeout | Environment | Quantization | Date                | Temperature | 
|------------|----------------|----------|-----------------------|---------|-------------|--------------|---------------------|-------------|
| baseline   | Salamadra7b    | 0.0169   | CPU:i5-10 RAM:16GB    | 60      | LM Studio   | IQ4_NL       | 2026-04-17           | 0.0     |
| prompt_eng  | Salamadra7b    |          |                       | 60     | LM Studio   | IQ4_NL       |  2026-04-17          | 0.0     |
| bs-CoT        | Salamadra7b    | 0.0674   | CPU:i5-10 RAM:16GB    | 60      | LM Studio   | IQ4_NL       | 2026-04-17           | 0.0     |
| baseline   | llama 3.2 1b   | 0.0888   | CPU:i5-10 RAM:16GB    | 120     | LM Studio   | Q8_0         | 2026-04-17           | 0.0     |
| baseline   | llama 3.2 1b   | 0.0647   | CPU:i5-10 RAM:16GB    | 60      | LM Studio   | Q8_0         | 2026-04-17           | 0.0     |
| prompt_eng  | llama 3.2 1b   | 0.0770  | CPU:i5-10 RAM:16GB    | 60      | LM Studio   | Q8_0         | 2026-04-17           | 0.0     |
| bs-CoT         | llama 3.2 1b   | 0.0761   | CPU:i5-10 RAM:16GB    | 60      | LM Studio   | Q8_0         | 2026-04-17           | 0.0     |
| baseline   | llama3.2:1b    | 0.022361941930435735 | CPU:i5-10 RAM:16GB  | 120     | Ollama     | Q8_0         |            | 0.1     |
| grammar_cd | llama3.2:1b    | 0.3340273764350468 | CPU:i5-10 RAM:16GB    | 120     | Ollama     | Q8_0         |            | 0.1     |
| grammar_cd_english | llama3.2:1b    | 0.0      | CPU:i5-10 RAM:16GB      | 120     | Ollama     | Q8_0         | 2026-04-29 | 0.1     |
| grammar_cd | llama3.2:1b    | 0.5076920854750769 | CPU:i5-10 RAM:16GB    | 120     | Ollama     | Q8_0         | 2026-05-09 10:32:23 | 0.2   |
| rag        | llama3.2:1b    | 0.4177550363875147 | CPU:i5-10 RAM:16GB    | 120     | Ollama     | Q8_0         | 2026-05-13 21:21:04 |
| rag        | llama-3.2-1b-instruct | 0.5723063828482695 | CPU:i5-10 RAM:16GB    | 120     | LM Studio  | Q8_0         | 2026-05-15 11:54:56 |
| prompt_eng_gcd  | llama 3.2 1b   | 0.4229  | CPU:i5-10 RAM:16GB    | 60      | Ollama   | Q8_0         | 2026-05-15 14:31:56 | 0.0     |
| rag_domain | llama-3.2-1b-instruct | 0.5358355913041172 | CPU:i5-10 RAM:16GB    | 120     | LM Studio  | Q8_0         | 2026-05-19 19:52:52 |
| rag_domain | llama-3.2-3b-instruct | 0.008895225759687634 | CPU:i5-10 RAM:16GB    | 120     | LM Studio  | Q8_0         | 2026-05-19 23:12:50 |

## Generation Parameters

The pipelines supports two optional generation parameters configurable via your `.env` file:

| Variable | Default | Description |
|---|---|---|
| `GENERATION_TEMPERATURE` | `0.1` | Controls creativity vs. determinism of the model output |
| `GENERATION_MAX_TOKENS` | `2048` | Maximum tokens the model may generate per call |

> **What happens if you omit a variable?**
> Both parameters have hardcoded fallback defaults in the agent's `__init__`:
> ```python
> self.temperature = float(os.getenv("GENERATION_TEMPERATURE", "0.1"))
> self.max_tokens  = int(os.getenv("GENERATION_MAX_TOKENS", "2048"))
> ```
> If `GENERATION_TEMPERATURE` is not set → the agent uses `0.1`.  
> If `GENERATION_MAX_TOKENS` is not set → the agent uses `2048`.  
> If **both** are missing → both defaults apply. The pipeline **never crashes** due to missing generation parameters.

### Recommended values per model

| Model | Provider | `GENERATION_TEMPERATURE` | `GENERATION_MAX_TOKENS` |
|---|---|---|---|
| Llama 3.2 1B | Ollama / LM Studio | `0.1` | `2048` |
| Llama 3.2 3B | Ollama / LM Studio | `0.1` | `2048` |
| Salamandra 7B | Ollama / LM Studio / vLLM | `0.1` | `2048` |
| Qwen 3 14B | Ollama / HuggingFace / vLLM | `0.1` | `4096` |

### Temperature guide

| Value | Effect | Use case |
|---|---|---|
| `0.0` | Fully deterministic | Maximum reproducibility between runs |
| `0.1` | Near-deterministic ✅ | **Recommended** — strict grounding, minimal hallucination |
| `0.3–0.5` | Moderate variation | Exploratory experiments |
| `0.7–1.0` | Creative / diverse | ❌ Not recommended — increases hallucination risk |

> **Note on the Efficiency Leaderboard**: Low temperature values reduce the number of retries and self-corrections required, directly lowering total token consumption — which improves your score on the secondary efficiency ranking.

### Example `.env` configuration for Qwen 3 14B (local Ollama)

```dotenv
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_API_KEY=ollama
MODEL=qwen3:14b
GENERATION_TEMPERATURE=0.1
GENERATION_MAX_TOKENS=4096
```

### Pipelines

* prompt_eng: Standard prompt-based extraction.
* rag: RAG-based extraction.
* grammar_cd: Extraction based on Grammar-Constrained Decoding.


### Members

| Name | Affiliation | Role |
| :--- | :--- | :--- |
| Yisel Clavel Quintero | University of Holguín (UHO) | PhD Student, Associate Professor  | 
| Dionis López Ramos | University of Oriente (UO) |  PhD, Full Professor | 
| Derek Naharai Herrera Domínguez | University of Computer Science (UCI) | Undergraduate Student | 

## License

This repository is licensed under the [**Apache License 2.0**](LICENSE).
