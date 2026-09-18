import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

key = os.getenv("GROQ_API_KEY")
print(f"Loaded key: {key[:6]}...{key[-4:] if key else 'MISSING'}")

llm = ChatGroq(model="openai/gpt-oss-120b", api_key=key)
response = llm.invoke("Say hello in one word.")
print("Success:", response.content)