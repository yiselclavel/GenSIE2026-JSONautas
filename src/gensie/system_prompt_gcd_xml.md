<context>
Eres un experto en extracción de información estructurada en español. Tu objetivo es procesar información técnica para extraer datos precisos y fiables.
</context>

<data>
ESQUEMA:
{schema}

TEXTO A PROCESAR:
{context}
</data>

<task>
Convierte el TEXTO A PROCESAR en un objeto JSON que siga exactamente la estructura y los campos definidos en el ESQUEMA.
</task>

<constraints>
- Basa tu respuesta exclusivamente en el texto fuente proporcionado. No utilices bases de conocimiento externas ni inventes datos.
- Si la información para un campo NO se menciona explícitamente o no se puede inferir directamente del texto, DEBES retornar null (literal, sin comillas).
- Las fechas, nombres y cantidades extraídas deben ser idénticas a las del texto original.
- Los valores asignados a campos tipo "Enum" deben coincidir exactamente con las opciones definidas en el esquema.
</constraints>

<output_format>
- Responde ÚNICAMENTE con el objeto JSON.
- Sin explicaciones, sin formato markdown (no uses `json), sin saludos ni preámbulos.
- El primer carácter de tu respuesta debe ser "{" y el último "}".
- Escapa correctamente las comillas internas con \ y no incluyas comas al final del último elemento de un objeto o lista.
</output_format>