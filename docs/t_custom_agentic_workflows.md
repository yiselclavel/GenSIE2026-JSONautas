# Técnica: Custom Agentic Workflow

## Revisión SOTA
La extracción de información guiada por esquemas en entornos zero-shot ha demostrado que las técnicas de inferencia son críticas para el éxito de los Modelos de Lenguaje Pequeños (SLMs). El marco GenSIE identifica correctamente que el rendimiento no reside en la escala del modelo, sino en la ingeniería del pipeline de inferencia.

- Agentes Únicos con ReAct: Investigaciones recientes (Yao et al., 2023) muestran que un único agente capaz de intercalar razonamiento y acción supera a los enfoques de "disparo único" (one-shot prompting) en tareas de extracción compleja. En lugar de coordinar múltiples agentes especializados, un solo agente puede autogestionar su bucle de pensamiento para corregir errores estructurales.

- Decodificación Restringida como Herramienta del Agente: Trabajos como Guidance y LMQL han probado que forzar la gramática JSON en el logit processor del modelo elimina casi por completo los errores de parsing. Para SLMs de 3B a 14B, esta técnica es no negociable para garantizar salidas válidas.

- Técnicas Anti-Alucinación en Agentes: Para cumplir con la política de Grounding de GenSIE, los agentes deben tener un mecanismo explícito de Verificación de Fuente. Estrategias como Self-Correction with Retrieval permiten al agente contrastar su salida JSON contra el texto original antes de finalizar la respuesta, penalizando el uso de conocimiento paramétrico externo.

## Propuesta
Se propone un flujo de trabajo Agentic Unificado y Agnóstico denominado SIE-Agent (Single Inference Engine Agent). La arquitectura consta de un único bucle de razonamiento autónomo que no depende de las características específicas del modelo subyacente (más allá de seguir instrucciones en español).

1. Arquitectura del Agente Único
El sistema opera bajo el paradigma ReAct (Reason + Act) encapsulado en una única instancia de agente. No hay orquestadores ni sub-agentes delegados.

- Entrada: Contexto (Texto), Instrucción (NL), Esquema JSON.
- Memoria a Corto Plazo: Almacena el historial de la conversación del agente consigo mismo (Observaciones y Acciones previas).
- Motor de Inferencia: Cualquier modelo SLM compatible con OpenAI API (Llama 3.2, Salamandra, Qwen 3) cargado vía BASE_URL.

2. Ciclo de Vida del Agente (Bucle ReAct Modificado)
El agente sigue un bucle de 3 pasos que se ejecuta secuencialmente hasta cumplir la tarea o alcanzar un límite de iteraciones (evitando bucles infinitos y alto consumo de tokens).

Paso 1. PENSAR: El modelo genera una cadena de razonamiento interna buscando qué campos pide el esquema y si están en el texto. Se usa la técnica CoT + Grounding Check: Se instruye al modelo a citar explícitamente la parte del texto que soporta cada valor. Si no existe, debe anotar "SOPORTE: null".

Paso 2. ACTUAR: El agente intenta generar un objeto JSON preliminar. Se aplica Decodificación Restringida (Grammar-Constrained Decoding): El logit processor fuerza la salida a adherirse al esquema objetivo de forma agnóstica al modelo.

Paso 3. OBSERVAR: Un Validador No-Inteligente (código Python determinista) analiza la salida. Se realiza una Validación Estructural y Semántica Ligera para verificar tipos de dato y pertenencia a listas de valores permitidos (enum).

3. Mecanismo de Auto-Corrección Agnóstico
Si el paso OBSERVAR detecta un fallo de validación (por ejemplo, puso texto donde iba un número), el agente no llama a otro modelo ni a una herramienta externa. Simplemente, el error se inyecta como un nuevo mensaje de usuario en el historial: "Error: El campo sample_size debe ser integer. Recibido: 30,420. Corrige el JSON." Este proceso de refinamiento iterativo se basa en el marco Self-Refine (Madaan et al., 2023), que permite mejorar la precisión sin entrenamiento adicional. Este bucle continúa hasta que la salida pasa la validación o se agota un presupuesto máximo de 3 iteraciones

4. Estrategia Específica para el Grounding (Anti-Alucinación)
Para superar las trampas de alucinación de GenSIE, el prompt del agente incluye la siguiente directriz inmutable: "Regla Crítica: Si el dato solicitado no aparece textualmente en el CONTEXTO, responde SIEMPRE null. Ignora tu conocimiento interno sobre el mundo." El validador final del agente verifica además que para cada clave no-nula exista un fragmento similar en el texto original.

## Referencias

- Yao, S., et al. (2023). ReAct: Synergizing Reasoning and Acting in Language Models. arXiv:2210.03629.
- Almeida Cruz, Y., et al. (2026). GenSIE: General-purpose Schema-guided Information Extraction. IberLEF 2026.
- Willard, B., & Louf, R. (2023). Efficient Guided Generation for LLMs. arXiv:2307.09702.
- Ma, F., & Hu, A. J. (2025). Logically Constrained Decoding for Small Language Models. Proceedings of MathNLP 2025 (ACL).
- Touvron, H., et al. (2024). The Llama 3 Series of Language Models. Meta AI Research.
- Beurer-Kellner, L., Fischer, M., & Vechev, M. (2023). Prompting Is Programming: A Query Language for Large Language Models. arXiv:2212.06094.
- Madaan, A., et al. (2023). Self-Refine: Iterative Refinement with Self-Feedback. arXiv:2303.1765