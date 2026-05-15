# Técnica: Ingeniería de instrucciones (Prompt Engineering)

## Revisión SOTA
La extracción de información estructurada mediante Modelos de Lenguaje (LLMs) ha evolucionado hacia la reducción de la carga cognitiva y la eliminación de la ambigüedad instructiva. Las investigaciones actuales destacan los siguientes puntos clave:

* **Two-Shot Anchoring:** Mondal et al. (2025) demuestran que proporcionar exactamente uno o dos ejemplos es el punto óptimo para guiar a los modelos hacia estructuras predefinidas. Añadir más ejemplos tiende a degradar la precisión y aumentar el costo sin beneficios marginales.
* **Principio "Less is More":** Shaik (2025) argumenta que en la extracción de información científica y técnica, la brevedad en las instrucciones ("instrucción directa") supera a los prompts narrativos o excesivamente detallados.
* **Aislamiento Semántico (SLOT/PROPEL):** El uso de estructuras jerárquicas y marcos como PROPEL (Mayilvaghanan et al., 2025) sugiere que los modelos pequeños (SLMs) responden mejor a directivas afirmativas y al aislamiento de datos mediante delimitadores claros.
* **Agnosticismo Tecnológico:** Para que una técnica sea efectiva en entornos heterogéneos, no debe depender de tokens específicos de una arquitectura, sino de la estructura lógica del mensaje (JSON/XML).
* **Impacto del Estilo de Formateo:** Elnashar et al. (2025) realizan una evaluación comparativa que demuestra cómo la elección del estilo de instrucción (JSON, YAML o XML) influye directamente en la precisión del modelo, sugiriendo que estructuras con delimitadores explícitos reducen los errores de sintaxis en la salida.


## Propuesta
Se proponen dos marcos de trabajo finales con máxima prioridad, optimizados para ser agnósticos al modelo y garantizar resultados deterministas en tareas de extracción.

### 1. Marco XML (Zonas Semánticas)
Este enfoque utiliza etiquetas estructurales para evitar la "confusión instrucción-datos". Su eficacia se apoya en las comparaciones de estilos de Elnashar et al. (2025), siendo la opción más robusta para modelos con ventanas de contexto medianas.

* **Estructura:**
    * `<context>`: Define el rol y escenario profesional.
    * `<data>`: Aísla el esquema objetivo y el texto fuente.
    * `<task>`: Declara la acción de transformación sin ambigüedad.
    * `<constraints>`: Establece barreras contra alucinaciones (regla de nulidad).
    * `<output_format>`: Define la forma física final (JSON puro).

### 2. system_prompt_gcd (Extracción de Alta Fidelidad)
Optimizado para modelos de baja latencia (SLMs de 1B a 8B). Prioriza la brevedad y la coherencia estructural.

* **Componentes Críticos:**
    * **Determinismo:** Prohibición de saludos o explicaciones.
    * **Tratamiento de Nulos:** Uso obligatorio de `null` literal para datos ausentes.
    * **Fidelidad Textual:** Extracción idéntica sin parafraseo.
    * **Implementación:** Se recomienda el uso de un agente orquestador (Python) para limpiar la salida de bloques markdown (```json).


## Referencias
Mondal, M., Dolamic, L., Cudré-Mauroux, P., & Audiffren, J. (2025). *Two Shots Are Enough: Reliable Constrained Generation with LLMs*. University of Fribourg.

Mayilvaghanan, K., Nathan, V., & Kumar, A. (2025). *PROPEL: Prompt Optimization with Expert Priors for Small and Medium-sized LLMs*. Observe.AI.

Shaik, S. (2025). *When it comes to scientific information extraction and LLMs, less is more*. DePaul University.

Wang, D. Y.-B., Shen, Z., Mishra, S. S., Xu, Z., Teng, Y., & Ding, H. (2025). *SLOT: Structuring the Output of Large Language Models*. Amazon Web Services.

Elnashar, A., White, J., & Schmidt, D. C. (2025). *Prompt engineering for structured data: a comparative evaluation of styles and LLM performance*. Vanderbilt University.