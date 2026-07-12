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
uv sync --group dev  # 125 packages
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
| grammar_cd | llama3.2:1b    | 0.48358592215876317 | GPU:L4 RAM:28GB    | 120     | Ollama     | Q8_0         | 2026-05-26 22:11:55 | 0.0 |
| grammar_cd_english | llama3.2:1b    | 0.0      | GPU:L4 RAM:28GB      | 120     | Ollama     | Q8_0         | 2026-04-29 | 0.1     |
| grammar_cd | llama3.2:1b    | 0.5076920854750769 | GPU:L4 RAM:28GB    | 120     | Ollama     | Q8_0         | 2026-05-09 10:32:23 | 0.2   |
| gramar_cd_prompt | llama3.2:3b    | 0.5193247966252033 | GPU:L4 RAM:28GB    | 120     | Ollama     | Q4_K_M         | 2026-05-12 19:13:04 | 0.0 |
| gramar_cd_cot_english | llama3.2:3b    | 0.5052943275756736 | GPU:L4 RAM:28GB    | 120     | Ollama     | Q4_K_M         | 2026-05-12 19:07:33 | 0.0 |
| gramar_cd_cot_spanish | llama3.2:3b    | 0.5293295634130697 | GPU:L4 RAM:28GB    | 120     | Ollama     | Q4_K_M         | 2026-05-12 19:09:29 | 0.0 |
| gramar_cd_cot_english | llama3.2:1b    | 0.3498260540852979 | GPU:L4 RAM:28GB    | 120     | Ollama     | Q8_0         | 2026-05-12 19:48:18 | 0.0 |
| gramar_cd_cot_spanish | llama3.2:1b    | 0.39077319553328577 | GPU:L4 RAM:28GB    | 120     | Ollama     | Q8_0         | 2026-05-12 19:49:58 | 0.0 |
| gramar_cd_prompt | llama3.2:1b    | 0.5118086536695139 | GPU:L4 RAM:28GB    | 120     | Ollama     | Q8_0         | 2026-05-26 22:42:58 | 0.0 |
| gramar_cd_cot_english | cas/salamandra-7b-instruct:latest | 0.4197145175416055 | GPU:L4 RAM:28GB    | 120     | Ollama     | Q4_K_M         | 2026-05-12 22:40:12 | 0.0 |
| gramar_cd_cot_spanish | cas/salamandra-7b-instruct:latest | 0.4072458052126317 | GPU:L4 RAM:28GB    | 120     | Ollama     | Q4_K_M         | 2026-05-12 22:55:39 | 0.0 |
| gramar_cd_prompt | cas/salamandra-7b-instruct:latest | 0.0732542805556554 | GPU:L4 RAM:28GBB    | 120     | Ollama     | Q4_K_M         | 2026-05-12 23:07:33 | 0.0 |
| gramar_cd_cot_english | qwen2.5:14b    | 0.6451892114918125 | GPU:L4 RAM:28GB    | 120     | Ollama     | Q4_K_M         | 2026-05-13 01:38:21 | 0.0 |
| gramar_cd_cot_spanish | qwen2.5:14b    | 0.6460631909987539 | GPU:L4 RAM:28GB    | 120     | Ollama     | Q4_K_M         | 2026-05-13 01:44:04 | 0.0 |
| gramar_cd_prompt | qwen2.5:14b    | 0.6172427061991608 | GPU:L4 RAM:28GB    | 120     | Ollama     | Q4_K_M         | 2026-05-13 01:51:22 | 0.0 |
| rag        | llama3.2:1b    | 0.4177550363875147 | CPU:i5-10 RAM:16GB    | 120     | Ollama     | Q8_0         | 2026-05-13 21:21:04 | 0.0 |
| prompt_eng_gcd  | llama 3.2 1b   | 0.4229  | CPU:i5-10 RAM:16GB    | 60      | Ollama   | Q8_0         | 2026-05-15 14:31:56 | 0.0     |
| rag_domain | llama-3.2-3b-instruct | 0.5207682440249949 | CPU:i5-10 RAM:16GB    | 120     | LM Studio  | Q4_K_M         | 2026-05-20 23:09:43 | 0.0 |
| rag_domain | llama-3.2-1b-instruct | 0.53383546389507 | CPU:i5-10 RAM:16GB    | 120     | LM Studio  | Q8_0         | 2026-05-26 15:41:44 | 0.0 |
| rag        | llama-3.2-1b-instruct | 0.49155803810186466 | CPU:i5-10 RAM:16GB    | 120     | LM Studio  | Q8_0         | 2026-05-29 02:48:57 | 0.0 |
| rag_domain_glove | llama-3.2-3b-instruct | 0.5975741505457657 | CPU:i5-10 RAM:16GB    | 120     | LM Studio  | Q4_K_M         | 2026-05-29 19:12:33 |
| rag_domain_glove | llama-3.2-1b-instruct | 0.5298514744366105 | CPU:i5-10 RAM:16GB    | 120     | LM Studio  | Q8_0         | 2026-05-29 13:18:27 | 0.0 |
| rag_domain_glove | llama-3.2-1b-instruct | 0.5265923252967991 | CPU:i5-10 RAM:16GB    | 120     | LM Studio  | Q8_0         | 2026-05-29 16:22:02 | 0.0 |
| rag_domain_glove | llama-3.2-1b-instruct | 0.53598724061912 | CPU:i5-10 RAM:16GB    | 120     | LM Studio  | Q8_0         | 2026-05-29 17:11:37 | 0.0 |
| grammar_cd | qwen3:14b      | 0.5970159139093292 | GPU:L4 RAM:28GB    | 60     | Ollama     | Q4_K_M         | 2026-06-25 22:20:06 | 0.0 |
| baseline   | qwen3:14b      | 0.5604379351004865 | GPU:L4 RAM:28GB    | 60     | Ollama     | Q4_K_M         | 2026-06-30 17:31:46 | 0.0 |
| grammar_cd | gemma4:e4b     | 0.5558656576688289 | GPU:L4 RAM:28GB    | 60     | Ollama     | Q4_K_M         | 2026-06-28 16:16:34 | 0.0 |
| baseline   | gemma4:e4b     | 0.4061296581515741 | GPU:T4 RAM:16GB    | 60     | Ollama     | Q4_K_M         | 2026-06-28 16:58:42 | 0.0 |
| prompt_eng | qwen3:14b      | 0.613406124299881 | GPU:L4 RAM:28GB    | 60     | Ollama     | Q4_K_M         | 2026-06-30 22:41:10 | 0.0 |
| rag        | qwen3:14b      | 0.5811802117588742 | GPU:L4 RAM:28GB    | 60     | Ollama     | Q4_K_M         | 2026-07-03 22:06:10 | 0.0 |
| rag        | gemma4:e4b     | 0.0      | GPU:T4 RAM:16GB    | 60     | Ollama     | Q4_K_M         | 2026-07-03 15:54:03 | 0.0 |
| prompt_eng | gemma4:e4b     | 0.3513243646932171 | GPU:T4 RAM:16GB    | 60     | Ollama     | Q4_K_M         | 2026-07-02 17:28:26 | 0.0 |
| rag        | qwen2.5:14b    | 0.7220280425138442 | GPU:T4 RAM:16GB    | 60     | Ollama     | Q4_K_M         | 2026-07-03 16:04:06 | 0.0 |

## Parameters

The pipelines support optional generation parameters configurable via your `.env` file:

| Variable | Default | Description |
|---|---|---|
| `TEMPERATURE` | `0.0` | Controls creativity vs. determinism of the model output |

> **What happens if you omit a variable?**
> The parameters have hardcoded fallback defaults in the agent's `__init__`:
> ```python
> self.temperature = float(os.getenv("TEMPERATURE", "0.1"))
> ...

If `TEMPERATURE` is not set → the agent uses `0.0`.  
The pipeline **never crashes** due to missing generation parameters.

### Temperature guide

| Value | Effect | Use case |
|---|---|---|
| `0.0` | Fully deterministic | Maximum reproducibility between runs **Recommended** |
| `0.1` | Near-deterministic ✅ | Strict grounding, minimal hallucination |
| `0.3–0.5` | Moderate variation | Exploratory experiments |
| `0.7–1.0` | Creative / diverse | ❌ Not recommended — increases hallucination risk |

> **Note on the Efficiency Leaderboard**: Low temperature values reduce the number of retries and self-corrections required, directly lowering total token consumption — which improves your score on the secondary efficiency ranking.

### Example `.env` configuration for Qwen 3 14B (local Ollama)

```dotenv
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_API_KEY=ollama
MODEL=qwen3:14b
TEMPERATURE=0.1
MAX_TOKENS=4096
```

### Pipelines

* prompt_eng: Standard prompt-based extraction.
* rag_domain: RAG-based extraction.
* grammar_cd: Extraction based on Grammar-Constrained Decoding.


### Members

| Name | Affiliation | Role |
| :--- | :--- | :--- |
| Yisel Clavel Quintero | University of Holguín (UHO) | PhD Student, Associate Professor  | 
| Dionis López Ramos | University of Oriente (UO) |  PhD, Full Professor | 
| Derek Naharai Herrera Domínguez | University of Computer Science (UCI) | Undergraduate Student | 
| Edivaldo Armindo Machado Gomes | University of Holguín (UHO) | MSc., Associate Researcher | 

## License

This repository is licensed under the [**Apache License 2.0**](LICENSE).
