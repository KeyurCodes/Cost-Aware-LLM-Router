"""Use the router from the official OpenAI SDK: only base_url changes.

    pip install openai
    llm-router serve --port 8080   # in another terminal
    python examples/openai_client.py
"""

from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")

resp = client.chat.completions.create(
    model="router/auto",  # or router/code, router/extraction ... to skip classification
    messages=[{"role": "user", "content": "Extract name and city as JSON: 'Asha moved to Pune.'"}],
)
print(resp.choices[0].message.content)
print(resp.model_extra.get("x_router"))  # which model answered, confidence, cost, attempts
