#!/bin/bash

# ==============================================================================
# Script de Instalación y Configuración de Modelos para GenSIE 2026
# ==============================================================================

set -e

echo "==========================================================="
echo "   GenSIE 2026 - Configuración de Modelos y Entorno LLM  "
echo "==========================================================="
echo ""

# 1. Validaciones
echo "[*] Validando dependencias..."

if ! command -v curl &> /dev/null; then
    echo "[X] Error: 'curl' no está instalado. Por favor instálalo e intenta de nuevo."
    exit 1
fi

if ! command -v ollama &> /dev/null; then
    echo "[!] Ollama no está instalado."
    read -p "¿Deseas instalar Ollama ahora? (s/n): " install_ollama
    if [[ "$install_ollama" =~ ^[sS]$ ]]; then
        echo "[*] Instalando Ollama..."
        curl -fsSL https://ollama.com/install.sh | sh
    else
        echo "[X] Ollama es requerido para la instalación local de modelos. Saliendo..."
        exit 1
    fi
else
    echo "[✓] Ollama está instalado."
fi

# Validar si el servicio de ollama está corriendo
if ! curl -s http://localhost:11434/api/tags &> /dev/null; then
    echo "[!] El servicio de Ollama no parece estar corriendo."
    echo "[*] Intentando iniciar 'ollama serve' en segundo plano..."
    nohup ollama serve > /dev/null 2>&1 &
    
    # Esperar hasta 10 segundos a que levante
    for i in {1..10}; do
        if curl -s http://localhost:11434/api/tags &> /dev/null; then
            echo "[✓] Servicio de Ollama iniciado correctamente en segundo plano."
            break
        fi
        sleep 1
    done

    # Si después del bucle sigue sin responder, fallamos
    if ! curl -s http://localhost:11434/api/tags &> /dev/null; then
        echo "[X] No se pudo iniciar el servicio automáticamente. Por favor ejecuta 'ollama serve' manualmente."
        exit 1
    fi
fi

echo "[✓] Todas las dependencias validadas."
echo ""

# 2. Definición de Modelos Disponibles
# Array de pares: "tag:nombre_display"
MODELS=(
        "llama3.1:8b|Llama 3.1 8b"
            "llama3.2:3b|Llama 3.2 3b"
                "llama3.2:1b|Llama 3.2 1b"
                    "cas/salamandra-7b-instruct|Salamandra 7b Instruct"
                        "qwen2.5:14b|Qwen 2.5 14b"
                            "qwen3:14b |Qwen 3 14B"
                                "gemma2:2b|Gemma 2b"
    "llama3.1:8b|Llama 3.1 8b"
    "llama3.2:3b|Llama 3.2 3b"
    "llama3.2:1b|Llama 3.2 1b"
    "cas/salamandra-7b-instruct|Salamandra 7b Instruct"
    "qwen2.5:14b|Qwen 2.5 14b"
    "qwen3:14b |Qwen 3 14B"
    "gemma2:2b|Gemma 2b"
    "phi4|Phi4"
    "gemma4:e4b| Gemma 4 E4B"
)

# Función para descargar un modelo por su tag
install_model() {
    local tag="$1"
    echo "[*] Ejecutando ollama pull $tag..."
    ollama pull "$tag"
    echo "[✓] Modelo $tag descargado/actualizado exitosamente."
}

# 3. Selección de Modelo
echo "==========================================================="
echo "   Selección de Modelo Local a Instalar (Vía Ollama)      "
echo "==========================================================="
echo "Selecciona el modelo que deseas descargar:"

idx=1
for entry in "${MODELS[@]}"; do
    # Separamos el tag y el nombre usando '|'
    tag="$(echo "$entry" | cut -d'|' -f1)"
    name="$(echo "$entry" | cut -d'|' -f2)"
    echo "$idx) $name  ($tag)"
    idx=$((idx + 1))
done
echo "$idx) Todos los modelos (descarga secuencial)"
NUMERO_TODOS=$idx
echo "$((idx + 1))) Ninguno (Solo configurar .env para plataforma externa)"
NUMERO_NINGUNO=$((idx + 1))
echo ""

read -p "Ingresa el número del modelo: " model_choice

if [ "$model_choice" == "$NUMERO_TODOS" ]; then
    echo "[*] Instalando TODOS los modelos..."
    for entry in "${MODELS[@]}"; do
        tag="$(echo "$entry" | cut -d'|' -f1)"
        install_model "$tag"
    done
    echo "[✓] Todos los modelos han sido descargados."
elif [ "$model_choice" == "$NUMERO_NINGUNO" ]; then
    echo "[*] Saltando instalación de modelo local."
elif [[ "$model_choice" =~ ^[0-9]+$ ]] && [ "$model_choice" -ge 1 ] && [ "$model_choice" -lt "$NUMERO_TODOS" ]; then
    entry="${MODELS[$((model_choice - 1))]}"
    tag="$(echo "$entry" | cut -d'|' -f1)"
    install_model "$tag"
else
    echo "[X] Opción inválida."; exit 1
fi

echo ""
# 3. Configuración del proyecto (.env)
echo "==========================================================="
echo "   Configuración del Entorno (.env) para GenSIE 2026      "
echo "==========================================================="
echo "¿Desde dónde consumirá la API tu contenedor de Docker?"
echo "1) Servidor Local (Ollama) en esta misma máquina"
echo "2) Servidor Externo (HuggingFace / OpenAI / Otro Servidor Remoto)"

read -p "Selecciona una opción: " env_choice

ENV_FILE="../.env"
echo "# Generado por scripts/install_models.sh" > $ENV_FILE

if [ "$env_choice" == "1" ]; then
    echo "[*] Configurando para Ollama Local."
    # Para docker, host.docker.internal resuelve a la máquina host.
    echo 'OPENAI_BASE_URL="http://host.docker.internal:11434/v1"' >> $ENV_FILE
    echo 'OPENAI_API_KEY="ollama"' >> $ENV_FILE
    echo "[✓] Configuración guardada en .env"
elif [ "$env_choice" == "2" ]; then
    echo "[*] Configurando para Plataforma Externa."
    read -p "Ingresa tu API Key (HuggingFace / OpenAI, etc): " api_key
    read -p "Ingresa la Base URL de la API (Ej: https://api.openai.com/v1 o HuggingFace URL): " base_url
    
    echo "OPENAI_BASE_URL=\"$base_url\"" >> $ENV_FILE
    echo "OPENAI_API_KEY=\"$api_key\"" >> $ENV_FILE
    echo "[✓] Configuración externa guardada en .env"
else
    echo "[X] Opción inválida. No se generó configuración."
fi

echo ""
echo "==========================================================="
echo " ¡Configuración Completada! "
echo "==========================================================="
echo "- Los modelos locales se corren con Ollama (estará corriendo en background o como demonio)."
echo "- El archivo .env en la raíz del proyecto ha sido modificado."
echo "- Recuerda revisar la lista de modelos elegidos."
echo "Para levantar el entorno Docker, ejecuta:"
echo "   docker compose up --build"
echo "==========================================================="
