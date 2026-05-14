# Parámetros de Inferencia de Modelos en Ollama (GenSIE)

Este documento detalla la compatibilidad y el uso de hiperparámetros de inferencia para modelos ejecutados localmente a través de Ollama y consumidos mediante el endpoint compatible con OpenAI.

## Resumen de Parámetros Configurados

Se han agregado los siguientes parámetros a la configuración del proyecto (`.env` y los agentes basados en `outlines`):

*   **`TOP_P`** (Ej: `1.0`): Soporte total. Controla la diversidad de la generación (nucleus sampling). Valores más bajos hacen la respuesta más enfocada.
*   **`FREQUENCY_PENALTY`** (Ej: `0.0`): Soporte total a través de la capa de compatibilidad de OpenAI. Penaliza tokens nuevos basados en su frecuencia existente en el texto generado hasta el momento.
*   **`PRESENCE_PENALTY`** (Ej: `0.0`): Soporte total a través de la capa de compatibilidad de OpenAI. Penaliza tokens nuevos basados en si ya han aparecido en el texto.
*   **`REPEAT_PENALTY`** (Ej: `1.0`): Es un parámetro nativo de Ollama (diferente a la nomenclatura estricta de OpenAI). Se ha inyectado dentro del diccionario `extra_body` para que Ollama lo reciba correctamente y evite repeticiones infinitas o bucles.
*   **`SEED`** (Ej: `42`): Soporte total. Utilizado para lograr determinismo en la generación de texto.

## Parámetros No Nativos o Ignorados

*   **`REASONING_EFFORT`** (Ej: `"medium"`): 
    *   Este es un parámetro específico de la API de OpenAI introducido para sus modelos de razonamiento (como `o1` o `o3-mini`).
    *   **Comportamiento en Ollama:** Actualmente, Ollama no tiene soporte nativo para un parámetro llamado `reasoning_effort`. Si se envía a través de la API, Ollama lo ignora de forma segura (no lanza un error de rechazo), pero no tiene efecto real sobre el modelo subyacente. 
    *   Para modelos de razonamiento local (como `DeepSeek-R1`), la "cantidad de pensamiento" suele controlarse de forma inherente por el propio prompt (CoT) o ampliando el límite de `max_tokens` (`num_predict` en Ollama).

## Métodos de Configuración

En este proyecto de GenSIE, estos parámetros se leen dinámicamente desde el archivo `.env` en cada ejecución, lo que permite cambiar su comportamiento sin tocar el código fuente.

Alternativamente, si deseas que el modelo tenga estos valores fijos en su binario/instancia, puedes incrustarlos en Ollama mediante un **`Modelfile`**:

```dockerfile
FROM llama3.2:1b

PARAMETER top_p 1.0
PARAMETER frequency_penalty 0.0
PARAMETER presence_penalty 0.0
PARAMETER repeat_penalty 1.0
PARAMETER seed 42
```

Y compilarlo con:
```bash
ollama create mi_modelo_personalizado -f Modelfile
```
