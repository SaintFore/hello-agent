from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

model_id = os.getenv("LLM_MODEL_ID")
api_key = os.getenv("LLM_API_KEY")
base_url = os.getenv("LLM_BASE_URL")

client = OpenAI(
    api_key=api_key,  # 平台颁发的令牌
    base_url=base_url,
)

response = client.chat.completions.create(
    model=model_id, messages=[{"role": "user", "content": "Hello!"}]
)
print(response.choices[0].message.content)
