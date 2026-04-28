import os
import sys
import subprocess
import platform
import shutil
import time
from pathlib import Path

# ==============================================================================
# Configuración de Modelos disponibles
# Cada entrada tiene:
#   "name"   → Nombre para mostrar en menú
#   "ollama" → Tag que usa `ollama pull`
#   "lms"    → Repo HuggingFace GGUF que usa `lms get`
#   "lms_id" → Identificador corto que LM Studio carga en runtime (para MODEL en .env)
# ==============================================================================
MODELS = {
    "1": {
        "name": "Llama 3.2 3B Instruct",
        "ollama": "llama3.2:3b",
        "lms": "lmstudio-community/Llama-3.2-3B-Instruct-GGUF",
        "lms_id": "llama-3.2-3b-instruct"
    },
    "2": {
        "name": "Llama 3.2 1B Instruct",
        "ollama": "llama3.2:1b",
        "lms": "lmstudio-community/Llama-3.2-1B-Instruct-GGUF",
        "lms_id": "llama-3.2-1b-instruct"
    },
    "3": {
        "name": "Salamandra 7B Instruct",
        "ollama": "hdnh2006/salamandra-7b-instruct",
        "lms": "cas/salamandra-7b-instruct-GGUF",
        "lms_id": "salamandra-7b-instruct"
    },
    "4": {
        "name": "Qwen 3 14B",
        "ollama": "qwen3:14b",
        "lms": "lmstudio-community/Qwen3-14B-GGUF",
        "lms_id": "qwen3-14b"
    }
}

# ==============================================================================
# Utilidades
# ==============================================================================

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')


def check_installations():
    """Verifica si ollama y lms están disponibles en el PATH."""
    print("--- Verificando instalaciones actuales ---")
    ollama_path = shutil.which("ollama")
    lms_path = shutil.which("lms")
    print(f"  Ollama         : {'✓ INSTALADO  → ' + ollama_path if ollama_path else '✗ NO ENCONTRADO'}")
    print(f"  LM Studio (lms): {'✓ INSTALADO  → ' + lms_path   if lms_path   else '✗ NO ENCONTRADO'}")
    return ollama_path, lms_path


def install_ollama():
    """Intenta instalar Ollama según el sistema operativo."""
    system = platform.system()
    print(f"\n[*] Sistema detectado: {system}")
    if system == "Windows":
        print("[*] Instalando Ollama vía winget...")
        try:
            subprocess.run(["winget", "install", "Ollama.Ollama"], check=True)
            print("[✓] Ollama instalado. Es posible que necesites reiniciar la terminal para que 'ollama' esté en el PATH.")
        except subprocess.CalledProcessError:
            print("[!] Falló la instalación automática. Descarga manualmente desde https://ollama.com/download")
    elif system == "Linux":
        print("[*] Instalando Ollama vía script oficial...")
        try:
            subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=True)
            print("[✓] Ollama instalado.")
        except subprocess.CalledProcessError:
            print("[!] Falló la instalación. Intenta manualmente: curl -fsSL https://ollama.com/install.sh | sh")
    elif system == "Darwin":
        print("[!] En macOS, instala Ollama con: brew install ollama")
        print("    o descárgalo desde: https://ollama.com/download")
    else:
        print(f"[!] Sistema '{system}' no soportado para instalación automática.")


def install_lms():
    """Intenta instalar LM Studio según el sistema operativo."""
    system = platform.system()
    if system == "Windows":
        print("[*] Instalando LM Studio vía winget...")
        try:
            subprocess.run(["winget", "install", "LMStudio.LMStudio"], check=True)
            print("[✓] LM Studio instalado.")
            print("[!] IMPORTANTE: Para usar el CLI 'lms', ábrelo en LM Studio → Configuración → CLI y actívalo.")
        except subprocess.CalledProcessError:
            print("[!] Falló la instalación automática. Descarga manualmente desde https://lmstudio.ai")
    else:
        print(f"[!] Para {system}, descarga LM Studio desde https://lmstudio.ai")
        print("    Luego activa el CLI desde la interfaz: Configuración → CLI → Enable")


def ensure_ollama_running():
    """Verifica que el servicio de Ollama esté activo; si no, lo intenta levantar."""
    import socket
    try:
        with socket.create_connection(("localhost", 11434), timeout=2):
            return True  # ya está corriendo
    except OSError:
        pass

    print("[!] El servicio de Ollama no está corriendo. Intentando iniciarlo en segundo plano...")
    try:
        if platform.system() == "Windows":
            subprocess.Popen(["ollama", "serve"],
                             creationflags=subprocess.CREATE_NEW_CONSOLE,
                             stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        else:
            subprocess.Popen(["ollama", "serve"],
                             stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        # Esperar hasta 10 segundos a que levante
        for _ in range(10):
            time.sleep(1)
            try:
                with socket.create_connection(("localhost", 11434), timeout=1):
                    print("[✓] Servicio de Ollama iniciado correctamente.")
                    return True
            except OSError:
                continue
    except FileNotFoundError:
        pass

    print("[✗] No se pudo iniciar Ollama automáticamente.")
    print("    Ejecuta 'ollama serve' en otra terminal e intenta de nuevo.")
    return False


def pull_ollama_model(tag: str) -> bool:
    """Descarga un modelo con ollama pull. Devuelve True si tuvo éxito."""
    try:
        subprocess.run(["ollama", "pull", tag], check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"[✗] Error al descargar '{tag}' con Ollama (código {e.returncode}).")
        return False


def get_lms_model(repo: str) -> bool:
    """Descarga un modelo con lms get. Devuelve True si tuvo éxito."""
    try:
        subprocess.run(["lms", "get", repo], check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"[✗] Error al descargar '{repo}' con LM Studio CLI (código {e.returncode}).")
        print("    Asegúrate de que el CLI esté activo y de que el repo sea correcto.")
        return False
    except FileNotFoundError:
        print("[✗] El comando 'lms' no fue encontrado. ¿Activaste el CLI dentro de LM Studio?")
        return False


def setup_env(model_name: str, backend: str):
    """
    Actualiza (o crea) el .env con OPENAI_BASE_URL, OPENAI_API_KEY y LLM_MODEL.
    backend: "ollama" | "lms"
    """
    env_path = Path(__file__).parent.parent / ".env"

    if backend == "ollama":
        base_url = "http://localhost:11434/v1"
        api_key  = "ollama"
    else:  # lms
        base_url = "http://localhost:1234/v1"
        api_key  = "lm-studio"

    new_vars = {
        "OPENAI_BASE_URL": base_url,
        "OPENAI_API_KEY":  api_key,
        "LLM_MODEL":       model_name,
    }

    lines = []
    if env_path.exists():
        with open(env_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

    updated_lines = []
    keys_handled  = set()

    for line in lines:
        handled = False
        for key in new_vars:
            if line.startswith(f"{key}="):
                updated_lines.append(f'{key}="{new_vars[key]}"\n')
                keys_handled.add(key)
                handled = True
                break
        if not handled:
            updated_lines.append(line)

    for key, value in new_vars.items():
        if key not in keys_handled:
            updated_lines.append(f'{key}="{value}"\n')

    with open(env_path, "w", encoding="utf-8") as f:
        f.writelines(updated_lines)

    print(f"\n[✓] Archivo .env actualizado: {env_path}")
    print(f"    OPENAI_BASE_URL = {base_url}")
    print(f"    OPENAI_API_KEY  = {api_key}")
    print(f"    LLM_MODEL       = {model_name}")


# ==============================================================================
# Flujo principal
# ==============================================================================

def main():
    clear_screen()
    print("========================================")
    print("   GenSIE - Local LLM Setup Script      ")
    print("========================================\n")

    ollama_ok, lms_ok = check_installations()

    # ── Ofrecer instalación de backends no detectados ──────────────────────────
    if not ollama_ok:
        choice = input("\n¿Deseas intentar instalar Ollama ahora? (s/n): ").strip().lower()
        if choice == 's':
            install_ollama()
            ollama_ok = shutil.which("ollama")
            if not ollama_ok:
                print("[!] Ollama aún no está en el PATH. Puede ser necesario reiniciar la terminal.")

    if not lms_ok:
        choice = input("\n¿Deseas intentar instalar LM Studio ahora? (s/n): ").strip().lower()
        if choice == 's':
            install_lms()
            lms_ok = shutil.which("lms")
            if not lms_ok:
                print("[!] 'lms' aún no está en el PATH. Actívalo en LM Studio y reinicia la terminal.")

    # ── Selección de Modelo ────────────────────────────────────────────────────
    print("\n--- Selección de Modelo ---")
    num_models  = len(MODELS)
    all_option  = str(num_models + 1)

    for k, v in MODELS.items():
        print(f"  {k}. {v['name']}")
    print(f"  {all_option}. Todos los modelos (descarga secuencial)")

    valid_choices = set(MODELS.keys()) | {all_option}
    model_choice  = input(f"\nSelecciona un modelo (1-{num_models}, o {all_option} para todos): ").strip()

    if model_choice not in valid_choices:
        print("[✗] Selección inválida.")
        return

    # ── Selección de Backend ───────────────────────────────────────────────────
    print("\n--- Selección de Ambiente ---")
    print(f"  1. Ollama     {'✓ Disponible' if ollama_ok else '✗ No detectado'}")
    print(f"  2. LM Studio  {'✓ Disponible' if lms_ok   else '✗ No detectado'}")

    backend_choice = input("\n¿Dónde deseas instalar el/los modelos? (1/2): ").strip()

    if backend_choice not in ("1", "2"):
        print("[✗] Selección inválida.")
        return

    if backend_choice == "1":
        if not ollama_ok:
            print("[✗] Ollama no está disponible. Instálalo primero.")
            return
        # Verificar que el servicio esté activo antes de intentar descargar
        if not ensure_ollama_running():
            return
        backend_name = "ollama"
    else:
        if not lms_ok:
            print("[✗] LM Studio CLI (lms) no está disponible.")
            print("    Ábrelo en LM Studio → Configuración → CLI → Enable.")
            return
        backend_name = "lms"

    # ── Instalar TODOS los modelos ─────────────────────────────────────────────
    if model_choice == all_option:
        print(f"\n[*] Descargando TODOS los modelos ({num_models} en total) via {backend_name.upper()}...")
        failed = []
        for k, m in MODELS.items():
            print(f"\n  → [{k}/{num_models}] {m['name']}")
            if backend_name == "ollama":
                ok = pull_ollama_model(m["ollama"])
            else:
                ok = get_lms_model(m["lms"])
            if not ok:
                failed.append(m["name"])

        print("\n" + "─" * 50)
        if failed:
            print(f"[!] {len(MODELS) - len(failed)}/{num_models} modelos descargados correctamente.")
            print(f"    Fallaron: {', '.join(failed)}")
        else:
            print(f"[✓] Todos los modelos ({num_models}) descargados correctamente.")

        print("\nNOTA: El .env no fue modificado (se descargaron múltiples modelos).")
        print("      Ejecuta el script nuevamente eligiendo un modelo individual para configurar el .env.")
        return

    # ── Instalar modelo individual ─────────────────────────────────────────────
    selected = MODELS[model_choice]
    print(f"\n[*] Descargando '{selected['name']}' via {backend_name.upper()}...")

    if backend_name == "ollama":
        ok = pull_ollama_model(selected["ollama"])
        final_model_name = selected["ollama"]
    else:
        ok = get_lms_model(selected["lms"])
        # Para el .env usamos el identificador corto que LM Studio expone en la API
        final_model_name = selected["lms_id"]

    if not ok:
        print("[!] La descarga falló. El .env no fue modificado.")
        return

    print(f"[✓] Modelo '{selected['name']}' descargado correctamente.")

    # ── Configuración de .env ──────────────────────────────────────────────────
    env_choice = input("\n¿Deseas actualizar el archivo .env con estos datos? (s/n): ").strip().lower()
    if env_choice == 's':
        setup_env(final_model_name, backend_name)
    else:
        base_url = "http://localhost:11434/v1" if backend_name == "ollama" else "http://localhost:1234/v1"
        api_key  = "ollama"                    if backend_name == "ollama" else "lm-studio"
        print("\nSaltando configuración de .env. Valores sugeridos para añadir manualmente:")
        print(f'  OPENAI_BASE_URL="{base_url}"')
        print(f'  OPENAI_API_KEY="{api_key}"')
        print(f'  LLM_MODEL="{final_model_name}"')

    print("\n--- Proceso finalizado ---")


if __name__ == "__main__":
    main()
