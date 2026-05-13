# Test Huggingface connection

import os
import json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

base_url = "https://router.huggingface.co/v1"
api_key = os.getenv("OPENAI_API_KEY")

print(f"Testing connection to: {base_url}")
client = OpenAI(base_url=base_url, api_key=api_key)

system_prompt = (
    "You are a helpful assistant that extracts information from text "
    "according to a given JSON schema. Return only the JSON object."
)
target_schema = {
    "type": "object",
    "properties": {"name": {"type": "string"}},
    "required": ["name"]
}
prompt = (
    f"Extract information from the following text:\n\nHola, mi nombre es Juan.\n\n"
    f"The target JSON schema is:\n{json.dumps(target_schema, indent=2)}"
)

try:
    response = client.chat.completions.create(
        model="Qwen/Qwen3.5-27B",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
    )
    print("Success with baseline-style call!")
    print(f"Response: {response.choices[0].message.content}")
except Exception as e:
    print(f"FAILED: {e}")
