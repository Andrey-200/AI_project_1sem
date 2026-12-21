from openai import OpenAI

client = OpenAI(
    api_key="ollama",
    base_url="http://" + "localhost:11434/v1"
)

response = client.chat.completions.create(
    model="qwen3:8b",
    messages=[{"role": "user", "content": "Say hello"}],
    max_tokens=100
)

print(repr(response.choices[0].message))
