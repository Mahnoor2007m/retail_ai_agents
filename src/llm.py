"""Optional Groq LLM. The system still answers without a key."""
import os

from dotenv import load_dotenv

load_dotenv()


def ask(system: str, user: str):
    """Return the model's reply, or None if there is no key or the call fails."""
    key = os.getenv("GROQ_API_KEY")
    if not key:
        return None
    try:
        from langchain_groq import ChatGroq

        model = ChatGroq(api_key=key, model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"), temperature=0)
        return model.invoke([("system", system), ("human", user)]).content
    except Exception as exc:
        print(f"LLM unavailable: {exc}")
        return None
