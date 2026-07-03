import os
import subprocess
import time
import socket
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse
from dotenv import set_key

# Path to the .env file in the project root
ENV_PATH = '.env'

def wait_for_port(port: int, host: str = 'localhost', timeout: int = 30):
    """Waits for a port to become available (server has started)."""
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            with socket.create_connection((host, port), timeout=1):
                return True
        except (ConnectionRefusedError, socket.timeout, OSError):
            time.sleep(1)
    return False

def update_env(key: str, value: str):
    """Updates a variable in the .env file"""
    print(f"[*] Updating {key} = {value} in .env")
    set_key(str(ENV_PATH), key, value, quote_mode="never")

def check_llm_service(base_url: str):
    """Checks if the LLM service (Ollama, LM Studio, etc.) is running."""
    if not base_url:
        return True
        
    try:
        parsed_url = urlparse(base_url)
        host = parsed_url.hostname or 'localhost'
        port = parsed_url.port
        
        if not port:
            return True
            
        with socket.create_connection((host, port), timeout=2):
            return True
    except (ConnectionRefusedError, socket.timeout, OSError):
        print(f"\n[!] ERROR CRITICO: No se pudo conectar al servicio LLM en {base_url}")
        if "11434" in str(port):
            print("    Parece que estas intentando usar Ollama, pero el servicio no esta corriendo.")
            print("    -> Por favor, abre una nueva terminal y ejecuta: ollama serve")
            print("    -> O inicia la aplicacion de escritorio de Ollama.")
        elif "1234" in str(port) or "1234" in base_url:
            print("    Parece que estas intentando usar LM Studio, pero el servidor no esta corriendo.")
            print("    -> Por favor, abre LM Studio, ve a la pestana 'Local Server' y presiona 'Start Server'.")
        else:
            print(f"    -> Por favor, asegurate de que el servidor en {base_url} este encendido y aceptando peticiones.")
        return False

def run_experiment(pipeline: str, model: str, base_url: str = None, api_key: str = None, data_dir: str = "data/starter"):
    """
    Executes a complete test:
    1. Updates the .env file so the configuration changes on disk.
    2. Starts the FastAPI server as a subprocess (forces .env reload).
    3. Runs the evaluation against the server.
    4. Shuts down the server upon completion.
    """
    print(f"\n{'='*60}")
    print(f"Starting Test: Pipeline='{pipeline}', Model='{model}'")
    print(f"{'='*60}")
    
    if base_url and not check_llm_service(base_url):
        print("[!] Abortando experimento debido a la falta de conexion con el LLM.")
        import sys
        sys.exit(1)
    
    # 1. Update the .env configuration file
    # By using set_key, we ensure the file on disk changes.
    update_env("MODEL", model)
    if base_url:
        update_env("OPENAI_BASE_URL", base_url)
    if api_key:
        update_env("OPENAI_API_KEY", api_key)
    
    server_process = None
    try:
        # 2. Start the FastAPI server
        # By opening a new process, the agent's Python scripts (e.g. grammar_cd_approach.py) 
        # will read the updated .env from scratch upon initialization.
        print("[*] Starting GenSIE server to apply the new configuration...")
        import sys
        process_env = os.environ.copy()
        process_env["PYTHONIOENCODING"] = "utf-8"
        process_env["PYTHONUTF8"] = "1"
        
        # Abrir archivo para logs del servidor
        log_file = open("server_logs.txt", "w", encoding="utf-8")
        
        server_process = subprocess.Popen(
            ["uv", "run", "gensie", "serve", "--port", "8000"],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=process_env
        )
        
        # 3. Wait for the server to be ready
        print("[*] Waiting for the server to be ready on port 8000...")
        if not wait_for_port(8000):
            print("[!] Error: The server did not start in time. Aborting test.")
            return
        print("[*] Server is ready!")
        
        # 4. Run the evaluation
        # Create the results folder if it doesn't exist
        Path("results").mkdir(exist_ok=True)
        report_file = f"results/report_{pipeline}_{model.replace('/', '_').replace(':', '_')}.json"
        
        print(f"[*] Running evaluation for '{pipeline}'...")
        eval_cmd = [
            "uv", "run", "gensie", "eval",
            "--data", data_dir,
            "--url", "http://localhost:8000",
            "--pipeline", pipeline,
            "--model", model,
            "--output", report_file
        ]
        
        subprocess.run(eval_cmd, check=True)
        print(f"[*] Evaluation completed. Report saved at: {report_file}")
        
        # 5. Update README.md results
        print(f"[*] Updating README.md table...")
        # Determine environment based on base_url
        env = "Unknown"
        if base_url:
            if "11434" in base_url:
                env = "Ollama"
            elif "1234" in base_url:
                env = "LM Studio"
        
        update_cmd = [
            sys.executable, "scripts/update_results.py",
            "--pipeline", pipeline,
            "--model", model,
            "--env", env,
            "--date", datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ]
        subprocess.run(update_cmd, check=True)
        
    except subprocess.CalledProcessError as e:
        print(f"[!] The evaluation failed with error code: {e.returncode}")
    finally:
        # 5. Terminate the server
        if server_process:
            print("[*] Stopping the GenSIE server...")
            if os.name == 'nt':
                subprocess.run(['taskkill', '/F', '/T', '/PID', str(server_process.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                server_process.terminate()
            server_process.wait(timeout=5)
            print("[*] Server stopped.\n")

if __name__ == "__main__":
    # Define here the test configurations you wish to run
    # You can modify base_url and api_key depending on whether you use ollama, lmstudio, etc.
    experiments = [
        # You can add more model or pipeline combinations here...
        # {
        #     "pipeline": "grammar_cd",
        #     "model": "qwen3:14b",
        #     "base_url": "http://localhost:11434/v1",
        #     "api_key": "ollama",   
        #     "data_dir": "data/test"
        # },
        #{
         #   "pipeline": "rag",
         #   "model": "gemma4:e4b",
         #   "base_url": "http://localhost:11434/v1",
         #   "api_key": "ollama",   
         #   "data_dir": "data/test"
        #},
         #       {
         #   "pipeline": "prompt_eng",
         #   "model": "gemma4:e4b",
         #   "base_url": "http://localhost:11434/v1",
         #   "api_key": "ollama",   
         #   "data_dir": "data/test"
        #},
                {
            "pipeline": "rag",
            "model": "qwen3:14b",
            "base_url": "http://localhost:11434/v1",
            "api_key": "ollama",   
            "data_dir": "data/test"
        },
        #{
         #   "pipeline": "rag",
         #   "model": "qwen2.5:14b",
         #   "base_url": "http://localhost:11434/v1",
         #   "api_key": "ollama",   
         #   "data_dir": "data/starter"
        #},
        # {
        #     "pipeline": "gramar_cd_prompt",
        #     "model": "llama3.2:1b",
        #     "base_url": "http://localhost:11434/v1",
        #     "api_key": "ollama",   
        #     "data_dir": "data/starter"
        # }, 
        #  {
        #     "pipeline": "rag",
        #     "model": "llama3.2:1b",
        #     "base_url": "http://localhost:11434/v1",
        #     "api_key": "ollama",   
        #     "data_dir": "data/starter"
        # }, 
        # {
        #     "pipeline": "baseline",
        #     "model": "llama3.2:1b",
        #     "base_url": "http://localhost:11434/v1",
        #     "api_key": "ollama",
        #     "data_dir": "data/simple"
        # }        
        # {
        #     "pipeline": "baseline",
        #     "model": "llama-3.2-1b-instruct",
        #     "base_url": "http://localhost:8000",
        #     "data_dir": "data/starter/"
        # },
        # {
        #     "pipeline": "prompt_eng",
        #     "model": "llama-3.2-1b-instruct",
        #     "base_url": "http://localhost:8000",
        #     "data_dir": "data/starter/"
        # },    
        # {
        #     "pipeline": "rag",
        #     "model": "llama-3.2-1b-instruct",
        #     "base_url": "http://127.0.0.1:1234/v1", # ubuntu 22.04
        #     "data_dir": "data/starter/"            
        # },
        #         {
        #     "pipeline": "rag",
        #     "model": "llama-3.2-3b-instruct",
        #     "base_url": "http://127.0.0.1:1234/v1", # ubuntu 22.04
        #     "data_dir": "data/starter/"            
        # },
        # {
        #     "pipeline": "rag",
        #     "model": "llama-3.2-1b-instruct",
        #     "base_url": "http://127.0.0.1:1234/v1", # ubuntu 22.04
        #     "data_dir": "data/starter/"            
        # },
        # {
        #     "pipeline": "rag",
        #     "model": "llama-3.2-3b-instruct",
        #     "base_url": "http://127.0.0.1:1234/v1", # ubuntu 22.04
        #     "data_dir": "data/starter/"            
        # },
        # {
        #     "pipeline": "rag_chunking",
        #     "model": "llama-3.2-1b-instruct",
        #     "base_url": "http://127.0.0.1:1234/v1", # ubuntu 22.04
        #     "data_dir": "data/simple/"            
        # },         
    ]
	
    print("Starting experiment suite...")
    for experiment in experiments:
        run_experiment(
            pipeline=experiment["pipeline"],
            model=experiment["model"],
            base_url=experiment.get("base_url"),
            api_key="sk-dummy",
            data_dir=experiment.get("data_dir", "data/starter")
        )
    print("All experiments have finished.")
