# Integración de Modelos Locales en el Proyecto GenSIE2026

De acuerdo con la documentación oficial del proyecto (`docs/submission.md` y `docs/starter-kit.md`), existe una restricción importante respecto a los requerimientos:

**Los requerimientos del proyecto indican explícitamente que NO debes descargar ni incluir los modelos pesados (como Qwen, Llama, Gemma, etc.) dentro del contenedor de Docker que vas a entregar.**

Aquí te explico detalladamente cómo lo plantea el proyecto y los pasos a seguir:

### 1. ¿Cómo funciona la arquitectura según las reglas?
- **El Contenedor del Agente (Tu código):** Se ejecutará en un entorno modesto de solo CPU ("modest CPU-only environment"). Aquí solo debe ir tu código en Python (FastAPI), tus prompts, la lógica de tu agente y dependencias ligeras (ej. scikit-learn o bases de datos locales para RAG).
- **El Servidor de Inferencia (El LLM):** Los organizadores hospedarán un servidor de inferencia compatible con OpenAI en hardware de alto rendimiento (8x NVIDIA A100 GPUs).
- **La Conexión:** Tu contenedor de Docker se comunicará con el modelo a través de red utilizando las variables de entorno `OPENAI_BASE_URL` y `OPENAI_API_KEY`.

Incluir un modelo pesado en tu contenedor de Docker está prohibido ("NO GPUs") y haría que tu contenedor consumiera demasiados recursos, fallando la evaluación que se corre en CPU.

### 2. Pasos a seguir (Para Desarrollo Local)
Si deseas utilizar Qwen (u otro modelo) para hacer **pruebas locales** mientras desarrollas, debes hacerlo corriendo el modelo *fuera* de tu contenedor de Docker (por ejemplo, en tu máquina host o en un servidor externo como lightning.ai o AWS).

**Paso 1: Levantar los modelos (Fuera de Docker)**
Se recomienda utilizar **Ollama** en un entorno externo/local. Ver el script `scripts/install_models.sh` provisto para automatizar esto.
Por ejemplo, puedes correr instancias para Qwen, Llama, etc:
```bash
ollama run qwen2:14b
```

**Paso 2: Configurar tu contenedor para conectarse a tu Qwen local o Externo**
En la carpeta raíz del proyecto `GenSIE2026-YiDiArCaDe`, abre o crea el archivo `.env`.

Configura las variables para que apunten al servidor donde ejecutaste Ollama:
```env
OPENAI_API_KEY="sk-dummy"
# Si corres ollama en tu misma máquina de Windows:
# OPENAI_BASE_URL="http://host.docker.internal:11434/v1"
# Si corres ollama en un servidor externo (ej. lightning.ai):
OPENAI_BASE_URL="http://<IP_DEL_SERVIDOR>:11434/v1"
```

**Paso 3: Levantar tu Agente de GenSIE**
Levanta el contenedor usando Docker Compose como indica el `README.md`:
```bash
docker compose up --build
```

**Paso 4: Evaluar**
Puedes lanzar el comando de evaluación indicando el modelo que tienes corriendo en tu servidor:
```bash
uv run gensie eval --data data/starter/ --url http://localhost:8000 --pipeline baseline --model qwen2:14b
```

### Conclusión
- **Para la entrega (submission):** Solo empaquetas tu código y herramientas en el `Dockerfile` original. Los organizadores inyectarán las variables requeridas y el LLM externo.
- **Para desarrollo:** Ejecutas el modelo en tu servidor externo con Ollama (usando `install_models.sh`) y usas el `.env` para conectar el contenedor del agente hacia el servidor.
