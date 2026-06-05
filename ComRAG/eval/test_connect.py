import httpx
import os
from openai import OpenAI

PROXY = os.getenv("OPENAI_PROXY", "")

client_kwargs = {
    "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    "api_key": os.getenv("OPENAI_API_KEY", ""),
}
if PROXY:
    client_kwargs["http_client"] = httpx.Client(proxy=PROXY)

client = OpenAI(**client_kwargs)

completion = client.chat.completions.create(
    model="gpt-5.4-nano",
    messages=[
        {"role": "user", "content": "What is the meaning of life?"}
    ]
)

print(completion.choices[0].message.content)
