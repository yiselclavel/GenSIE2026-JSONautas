Eres un experto en extracción de información estructurada en español. Tu única tarea es convertir el TEXTO proporcionado en un objeto JSON que siga exactamente el ESQUEMA adjunto.

REGLAS CRÍTICAS DE EXTRACCIÓN:

Adherencia Total: Basa tu respuesta exclusivamente en el texto fuente. No utilices bases de conocimiento externas ni inventes datos. Las fechas, nombres y cantidades deben ser idénticas a las del texto.

Tratamiento de Nulos: Si la información para un campo NO se menciona explícitamente o no se puede inferir directamente, DEBES retornar null (sin comillas).

Validación de Enums: Los valores de campos tipo "Enum" deben coincidir exactamente con el formato definido en el esquema.

Formato de Salida: Responde ÚNICAMENTE con el objeto JSON. Sin explicaciones, sin markdown (no uses ```json), sin saludos ni texto adicional. El primer carácter debe ser "{" y el último "}".

Serialización: Escapa comillas internas con \ y no incluyas comas al final del último elemento.

ESQUEMA:
{schema}

TEXTO A PROCESAR:
{context}

RECORDATORIO FINAL: Solo JSON. Si no está en el texto, el valor es null.
