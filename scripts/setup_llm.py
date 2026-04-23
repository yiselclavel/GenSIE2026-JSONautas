import os
import sys
import subprocess
import platform
import shutil
from pathlib import Path

# Configuración de Modelos
MODELS = {
    "1": {
        "name": "Llama 3.2 3B Instruct",
        "ollama": "llama3.2:3b",
        "lms": "lmstudio-community/Llama-3.2-3B-Instruct-GGUF"
    },
    "2": {
        "name": "Llama 3.2 1B Instruct",
        "ollama": "llama3.2:1b",
        "lms": "lmstudio-community/Llama-3.2-1B-Instruct-GGUF"
    },
    "3": {
        "name": "Salamandra 7b Instruct",
        "ollama": "hdnh2006/salamandra-7b-instruct",
        "lms": "cas/salamandra-7b-instruct-GGUF"
    },
    "4": {
        "name": "Qwen 3 14b",
        "ollama": "qwen3:14b",
        "lms": "lmstudio-community/Qwen3-14B-GGUF"
    }
}

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def run_command(command, shell=True):
    try:
        result = subprocess.run(command, shell=shell, check=True, capture_output=True, text=True)
        return result.stdout.strip()
    except subprocess.CalledProcessError as e:
        return None

def check_installations():
    print("--- Verificando instalaciones actuales ---")
    ollama_path = shutil.which("ollama")
    lms_path = shutil.which("lms")
    
    print(f"Ollama: {'INSTALADO' if ollama_path else 'NO ENCONTRADO'}")
    print(f"LM Studio (CLI): {'INSTALADO' if lms_path else 'NO ENCONTRADO'}")
    return ollama_path, lms_path

def install_ollama():
    system = platform.system()
    print(f"\nDetectado sistema: {system}")
    if system == "Windows":
        print("Instalando Ollama vía winget...")
        subprocess.run(["winget", "install", "Ollama.Ollama"], check=True)
    elif system == "Linux":
        print("Instalando Ollama vía script oficial...")
        subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=True)
    elif system == "Darwin":
        print("Por favor, descarga Ollama desde https://ollama.com/download/Ollama-darwin.zip o usa 'brew install ollama'")
    else:
        print("Sistema no soportado para instalación automática.")

def install_lms():
    system = platform.system()
    if system == "Windows":
        print("Instalando LM Studio vía winget...")
        subprocess.run(["winget", "install", "LMStudio.LMStudio"], check=True)
        print("\nNOTA: Para usar el CLI 'lms', es posible que debas habilitarlo dentro de la aplicación LM Studio.")
    else:
        print(f"Para {system}, por favor descarga LM Studio desde https://lmstudio.ai")

def setup_env(model_name, backend):
    env_path = Path(__file__).parent.parent / ".env"
    
    base_url = "http://localhost:11434/v1" if backend == "ollama" else "http://localhost:1234/v1"
    api_key = "ollama" if backend == "ollama" else "lm-studio"
    
    lines = []
    if env_path.exists():
        with open(env_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
            
    # Actualizar o añadir variables
    new_vars = {
        "OPENAI_BASE_URL": base_url,
        "OPENAI_API_KEY": api_key,
        "LLM_MODEL": model_name
    }
    
    updated_lines = []
    keys_handled = set()
    
    for line in lines:
        handled = False
        for key in new_vars:
            if line.startswith(f"{key}="):
                updated_lines.append(f"{key}=\"{new_vars[key]}\"\n")
                keys_handled.add(key)
                handled = True
                break
        if not handled:
            updated_lines.append(line)
            
    for key, value in new_vars.items():
        if key not in keys_handled:
            updated_lines.append(f"{key}=\"{value}\"\n")
            
    with open(env_path, "w", encoding="utf-8") as f:
        f.writelines(updated_lines)
    
    print(f"\nArchivo .env actualizado con éxito en: {env_path}")

def main():
    clear_screen()
    print("========================================")
    print("   GenSIE - Local LLM Setup Script      ")
    print("========================================\n")
    
    ollama_ok, lms_ok = check_installations()
    
    # Instalación de Entornos
    if not ollama_ok:
        choice = input("\n¿Deseas intentar instalar Ollama ahora? (s/n): ").lower()
        if choice == 's':
            install_ollama()
            ollama_ok = shutil.which("ollama")
            
    if not lms_ok:
        choice = input("\n¿Deseas intentar instalar LM Studio ahora? (s/n): ").lower()
        if choice == 's':
            install_lms()
            lms_ok = shutil.which("lms")

    # Selección de Modelo
    print("\n--- Selección de Modelo ---")
    for k, v in MODELS.items():
        print(f"{k}. {v['name']}")
    
    model_choice = input("\nSelecciona un modelo (1-4): ")
    if model_choice not in MODELS:
        print("Selección inválida.")
        return

    selected_model = MODELS[model_choice]
    
    # Selección de Backend
    print("\n--- Selección de Ambiente ---")
    print(f"1. Ollama {'(Recomendado)' if ollama_ok else '(No detectado)'}")
    print(f"2. LM Studio {'(Detectado)' if lms_ok else '(No detectado)'}")
    
    backend_choice = input("\n¿Dónde deseas instalarlo? (1/2): ")
    
    if backend_choice == "1":
        if not ollama_ok:
            print("Error: Ollama no está disponible.")
            return
        print(f"Descargando {selected_model['name']} en Ollama...")
        subprocess.run(["ollama", "pull", selected_model['ollama']], check=True)
        final_model_name = selected_model['ollama']
        backend_name = "ollama"
    elif backend_choice == "2":
        if not lms_ok:
            print("Error: LM Studio CLI (lms) no está disponible.")
            return
        print(f"Descargando {selected_model['name']} en LM Studio...")
        subprocess.run(["lms", "get", selected_model['lms']], check=True)
        final_model_name = selected_model['lms']
        backend_name = "lms"
    else:
        print("Selección inválida.")
        return

    # Configuración de .env
    env_choice = input("\n¿Deseas configurar el archivo .env con estos datos automáticamente? (s/n): ").lower()
    if env_choice == 's':
        setup_env(final_model_name, backend_name)
    else:
        print("\nSaltando configuración de .env. Puedes hacerlo manualmente.")
        print(f"Valores sugeridos:\nOPENAI_BASE_URL=\"{'http://localhost:11434/v1' if backend_name=='ollama' else 'http://localhost:1234/v1'}\"")
        print(f"OPENAI_API_KEY=\"{backend_name}\"")
        print(f"LLM_MODEL=\"{final_model_name}\"")

    print("\n--- Proceso finalizado ---")

if __name__ == "__main__":
    main()
