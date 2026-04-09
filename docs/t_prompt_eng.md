# Técnica: Ingeniería de instrucciones (Prompt Engineering)

## Revisión SOTA
El panorama de la Ingeniería de Instrucciones (Prompt Engineering) en 2026 se define por la transición de comandos intuitivos a sistemas de "programación de lenguaje natural" altamente estructurados.

1. Metodologías de Base: Se han consolidado técnicas como el Role Prompting y el Few-shot, pero la innovación real reside en el Chain-of-Thought (CoT) aplicado a la extracción. En lugar de pedir el JSON directamente, se guía al modelo para que realice un razonamiento intermedio, lo que puede mejorar la precisión en tareas de extracción en modelos de parámetros reducidos (SLMs).
2. Extracción con Restricciones: El estado del arte destaca el Constrained Decoding y frameworks como SPIRES. Estas técnicas aseguran que la salida del modelo no solo sea coherente, sino que se ajuste estrictamente a gramáticas o esquemas JSON Schema (OpenAPI 3.0), una necesidad crítica para la integración de datos en sistemas automáticos.
3. Especialización en SLMs: Investigaciones como PromptTailor y S2LPP demuestran que los modelos pequeños (<14B) no deben tratarse como versiones reducidas de los LLMs. Requieren instrucciones más explícitas, descomposición de tareas y un manejo del contexto optimizado para evitar la saturación de su ventana de atención.
4. Optimización y Automatización: El surgimiento del Automatic Prompt Engineering (APE) permite que algoritmos evolutivos o modelos de ML optimicen las instrucciones de forma autónoma, buscando el equilibrio ideal entre precisión (F1-score) y eficiencia de tokens.

## Propuesta
Una arquitectura de extracción de tres niveles diseñada para maximizar el rendimiento, centrada en la fidelidad al texto (grounding) y la eficiencia operativa.

Nivel 1: El Prompt como Contrato Formal
- Utilizar una plantilla de Contrato Explícito. Ej:


### ROL_SISTEMA
[cite_start]Actúa como un Agente de Extracción de Información de Alta Fidelidad especializado en el entorno GenSIE 2026[cite: 6, 32]. [cite_start]Tu prioridad absoluta es el "Grounding" (anclaje textual): solo extraes información que esté explícitamente presente o sea lógicamente inferible del texto proporcionado[cite: 61, 75].

### REGLAS_DE_CONTRATO
<reglas>
1. [cite_start]OBLIGACIÓN_NULL: Si un campo solicitado en el ESQUEMA no existe en el CONTEXTO, debes retornar `null`[cite: 63, 76].
2. PROHIBICIÓN_PARAMÉTRICA: Ignora tus conocimientos previos. [cite_start]Si el texto omite un dato (ej. una fecha famosa), usa `null` aunque tú conozcas la respuesta[cite: 62, 148].
3. [cite_start]INTEGRIDAD_ESTRUCTURAL: El formato de salida debe ser estrictamente JSON, cumpliendo con el esquema OpenAPI 3.0 proporcionado[cite: 70, 74].
4. [cite_start]ENUM_STRICT: Para campos con valores permitidos (enum), selecciona únicamente la opción que mejor represente la inferencia semántica del texto[cite: 71, 145].
5. [cite_start]IDIOMA: Realiza la extracción manteniendo la terminología técnica del CONTEXTO en español[cite: 68].
</reglas>

### DATOS_DE_ENTRADA
<instruccion>
[cite_start]{instruction} [cite: 69]
</instruccion>

<esquema_target>
[cite_start]{schema} [cite: 70]
</esquema_target>

<contexto_fuente>
=== INICIO DEL TEXTO ===
[cite_start]{context} [cite: 67, 68]
=== FIN DEL TEXTO ===
</contexto_fuente>

### PROCESO_DE_VERIFICACIÓN (Paso a Paso)
<pasos_internos>
1. [cite_start]Analiza el esquema y mapea cada campo contra el contexto[cite: 53].
2. [cite_start]Identifica si la información es Extractiva (copia fiel) o Inferencial (requiere razonamiento semántico)[cite: 58].
3. [cite_start]Filtra cualquier dato que no provenga del texto[cite: 61].
4. [cite_start]Valida que el objeto JSON final no contenga texto adicional ni explicaciones[cite: 73].
</pasos_internos>

### RESULTADO_JSON

- Esta técnica define roles, objetivos y, fundamentalmente, Reglas Obligatorias que actúan como "guardrails". Se enfatiza el uso de valores null para evitar alucinaciones cuando la información no existe en el texto, obligando al modelo a priorizar la evidencia textual sobre su conocimiento previo.

Nivel 2: Ingeniería en Tiempo de Inferencia (Inference-time)
- CoT Estructurado: Implementar un proceso de dos pasos donde el modelo primero analiza cada campo del esquema frente al texto y luego genera el JSON.
- Bucle de Autocorrección: Si la validación del esquema JSON falla o se detectan inconsistencias, el sistema realiza hasta 3 intentos de corrección inyectando el error específico en el nuevo prompt.
- Decodificación Guiada: Aplicar restricciones gramaticales para asegurar que la estructura JSON sea siempre válida, minimizando el desperdicio de tokens por errores sintácticos.

Nivel 3: Optimización Específica para SLMs
- Descomposición Dinámica: Dividir esquemas complejos en sub-tareas manejables por modelos pequeños.
- Gestión Eficiente de Tokens: Eliminar redundancias en las instrucciones y priorizar el uso de few-shot dinámico solo cuando la complejidad del campo lo requiera.


## Referencias

- Piad-Morffis, A., et al. (2026). GenSIE: General-purpose Schema-guided Information Extraction. Task Proposal for IberLEF 2026.
- Xu, Y., et al. (2025). PromptTailor: Multi-turn Intent-Aligned Prompt Synthesis for Lightweight LLMs. EMNLP 2025.
- Dinh, T. A., et al. (2025). ZeroSemble: Robust and Efficient Zero-Shot Document Information Extraction. XLLM 2025.
- Debnath, T., et al. (2025). A Comprehensive Survey of Prompt Engineering Techniques in LLMs. TechRxiv.
- Chen, X., et al. (2025). S2LPP: Small-to-Large Prompt Prediction across LLMs. arXiv:2505.20097.
- NuMind (2025). NuExtract-1.5. Modelos especializados en extracción estructurada.