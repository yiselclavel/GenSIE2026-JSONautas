""" 
gensie escucha http://localhost:8000
LMStudio escucha en http://localhost:1234/v1
Este adaptador escucha en 8080 y envía a LMStudio (1234).
Luego de ejecutar, se debe copiar en otra consola powershell 
el comando 'gensie eval' con las opciones del experimento a correr.
"""
from fastapi import FastAPI, HTTPException, Request, Query
from typing import Dict, Any, Optional
import httpx
import os
import json
import uvicorn
from pydantic import BaseModel, Field

app = FastAPI(title="LM Studio Adapter for GenSIE")

# Configuración
LM_STUDIO_URL = os.getenv("LM_STUDIO_URL", "http://127.0.0.1:1234/v1")
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "llama-3.2-1b-instruct")

print(f"🔧 Configuración:")
print(f"   LM Studio URL: {LM_STUDIO_URL}")
print(f"   Modelo por defecto: {DEFAULT_MODEL}")

# Definir el modelo Task según server.py
class TaskModel(BaseModel):
    id: str
    input_text: str
    instruction: str
    target_schema: Dict[str, Any]
    output: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

@app.get("/info")
async def get_info():
    """Endpoint /info que GenSIE espera"""
    print(f"📞 GET /info")
    return {
        "team_name": "Mi Equipo LM Studio",
        "institution": "Local Development",
        "pipelines": [
            {"name": "baseline", "description": "LM Studio con Llama 3.1 8B"},
            {"name": "rag", "description": "LM Studio RAG"}
        ]
    }

@app.post("/run")
async def run_task(
    task: TaskModel,
    pipeline: str = Query("baseline", description="Name of the pipeline to execute"),
    model: str = Query(..., description="The exact model name to use for inference"),
) -> Dict[str, Any]:
    """
    Endpoint /run que GenSIE espera - Recibe un Task directamente
    """
    print(f"\n🚀 POST /run")
    print(f"   Pipeline: {pipeline}")
    print(f"   Model: {model}")
    print(f"   Task ID: {task.id}")
    
    # Construir el prompt usando el mismo método que get_input_prompt()
    prompt = (
        f"{task.instruction}\n\n"
        f"SCHEMA:\n{json.dumps(task.target_schema, indent=2)}\n\n"
        f"TEXT:\n{task.input_text}"
    )
    
    print(f"📝 Longitud del prompt: {len(prompt)} caracteres")
    print(f"📝 Instrucción: {task.instruction[:100]}...")
    print(f"📝 Texto input: {task.input_text[:100]}...")
    
    # Llamar a LM Studio
    async with httpx.AsyncClient(timeout=120.0) as client:
        system_message = """You are a precise data extraction agent. 
Extract the requested information from the text following the provided schema.
Respond ONLY with valid JSON that matches the schema.
Do not include any explanatory text, markdown formatting, or code blocks.
Respond with pure JSON only."""
        
        lm_studio_payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_message},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.0,
            "max_tokens": 4096
        }
        
        print(f"🔄 Enviando a LM Studio: {LM_STUDIO_URL}/chat/completions")
        
        try:
            response = await client.post(
                f"{LM_STUDIO_URL}/chat/completions",
                json=lm_studio_payload
            )
            
            if response.status_code != 200:
                print(f"❌ LM Studio error: {response.status_code}")
                print(f"   Response: {response.text[:500]}")
                raise HTTPException(
                    status_code=500, 
                    detail=f"LM Studio error: {response.text}"
                )
            
            result = response.json()
            content = result["choices"][0]["message"]["content"]
            
            print(f"✅ Respuesta recibida ({len(content)} chars)")
            
            # Limpiar markdown
            content = content.strip()
            if content.startswith("```json"):
                content = content[7:]
            elif content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()
            
            # Parsear JSON
            try:
                parsed = json.loads(content)
                print(f"✅ JSON parseado correctamente")
                return parsed
                
            except json.JSONDecodeError as e:
                print(f"⚠️ Error parseando JSON: {e}")
                print(f"   Content: {content[:300]}...")
                # Intentar reparar JSON común
                # Algunos modelos añaden texto antes/después
                import re
                json_match = re.search(r'\{.*\}(?:\s*$)', content, re.DOTALL)
                if json_match:
                    try:
                        parsed = json.loads(json_match.group())
                        print(f"✅ JSON extraído con regex")
                        return parsed
                    except:
                        pass
                
                return {
                    "_error": f"Failed to parse JSON: {str(e)}",
                    "_raw_output": content[:1000],
                    "_task_id": task.id
                }
                
        except httpx.TimeoutException:
            print(f"❌ Timeout conectando a LM Studio")
            raise HTTPException(status_code=504, detail="LM Studio timeout")
        except Exception as e:
            print(f"❌ Error inesperado: {e}")
            raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    """Health check"""
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(f"{LM_STUDIO_URL}/models")
            if resp.status_code == 200:
                return {"status": "ok", "lm_studio": "connected"}
    except:
        pass
    return {"status": "degraded", "lm_studio": "disconnected"}

@app.get("/")
async def root():
    return {
        "service": "LM Studio Adapter for GenSIE",
        "endpoints": ["GET /info", "POST /run", "GET /health"],
        "expected_task_format": {
            "id": "string",
            "input_text": "string",
            "instruction": "string", 
            "target_schema": "object",
            "metadata": "object"
        }
    }

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 LM STUDIO ADAPTER FOR GENSIE")
    print("="*60)
    print(f"📡 Servidor: http://0.0.0.0:8000")
    print(f"🔄 LM Studio: {LM_STUDIO_URL}")
    print(f"🤖 Modelo: {DEFAULT_MODEL}")
    print("\n📝 Comando para evaluar:")
    print(f"   gensie eval --data data/starter/ --url http://localhost:8000 \\")
    print(f"     --pipeline baseline --model {DEFAULT_MODEL}")
    print("="*60 + "\n")
    
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")