# Evaluation Instructions

This guide provides detailed instructions on how to automate and run multiple evaluations using different pipelines, models, and API endpoints in the GenSIE project.

## Overview

When running evaluations, simply modifying parameters in-memory is often insufficient because the agent classes are initialized when the FastAPI server starts. The `scripts/run_experiments.py` script automates the process of testing multiple setups properly. 

It handles the following lifecycle for each configured experiment:
1. **Environment Update**: Dynamically updates the `.env` configuration file using `python-dotenv` (e.g., changing `MODEL`, `OPENAI_BASE_URL`, `OPENAI_API_KEY`) ensuring the changes are persisted to disk.
2. **Server Initialization**: Spawns the `gensie serve` background process. By starting a fresh server process, it ensures the newly updated environment variables are accurately loaded by the Python scripts and agents (like `grammar_cd_approach.py` or `cuba_gen_ia.py`).
3. **Execution**: Waits for the server to be ready and runs the `gensie eval` suite against it.
4. **Cleanup**: Automatically terminates the server after the evaluation finishes, preparing the environment for a clean start in the next experiment.

## Configuration

To add or modify the experiments you want to run, open `scripts/run_experiments.py` and locate the `pruebas` (experiments) list at the bottom of the file inside the `if __name__ == "__main__":` block.

### Example Configuration

```python
pruebas = [
    # Example 1: Local execution using Ollama
    {
        "pipeline": "grammar_cd",
        "model": "meta-llama/Llama-3.2-1B-Instruct",
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama"
    },
    # Example 2: Comparing the baseline pipeline with the same local model
    {
        "pipeline": "baseline",
        "model": "meta-llama/Llama-3.2-1B-Instruct",
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama"
    },
    # Example 3: Remote execution using Hugging Face Serverless Inference
    {
        "pipeline": "qwen_advanced",
        "model": "Qwen/Qwen3-14B",
        "base_url": "https://router.huggingface.co/v1",
        "api_key": "hf_YourHuggingFaceTokenHere"
    }
]
```

### Parameters

- **`pipeline`**: The exact name of the pipeline as registered in your `CubaGenIAParticipant` or `OfficialParticipant` class (e.g., `baseline`, `grammar_cd`, `llama_advanced`).
- **`model`**: The specific model identifier required by the API endpoint.
- **`base_url`** *(Optional)*: The base URL for the OpenAI-compatible API (e.g., your local Ollama port, LM Studio, or a cloud provider endpoint).
- **`api_key`** *(Optional)*: The access token required by the endpoint.

## Running the Experiments

Ensure your environment is correctly set up and synchronized with `uv`. To start the automated test suite, execute the following command from the root of the project:

```bash
uv run scripts/run_experiments.py
```

The script will provide real-time console output indicating:
- The updating of the `.env` variables.
- The status of the server startup.
- The evaluation metrics and progress for each task instance.
- The successful shutdown of the server.

## Accessing Results

After the experiments finish executing, all JSON evaluation reports are automatically saved in the `results/` directory at the project root.

The generated report files follow this naming convention:
`report_{pipeline}_{sanitized_model_name}.json`

### Leaderboard Generation

Once you have gathered results from multiple different configurations, you can easily compare their performance using the built-in CLI leaderboard command:

```bash
uv run gensie leaderboard results/
```

This will print a formatted table ranking all of your experiment runs based on their Micro-F1 scores, grouped by dataset and model.
