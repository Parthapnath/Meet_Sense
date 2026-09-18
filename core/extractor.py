import os
import json
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

_llm = None


def load_llm():
    global _llm
    if _llm is None:
        print("loading Groq LLM for extraction ...")
        _llm = ChatGroq(
            model="openai/gpt-oss-120b",
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0,  # extraction should be literal, not creative
        )
    return _llm


EXTRACTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You read meeting/video transcripts and pull out three things: action items, "
     "key decisions, and open questions.\n"
     "Respond with ONLY a JSON object, no markdown fences, no extra text, in exactly this shape:\n"
     '{{"action_items": ["..."], "key_decisions": ["..."], "open_questions": ["..."]}}\n'
     "If a category has nothing relevant, return an empty list for it. "
     "Do not invent items that aren't supported by the transcript."),
    ("human", "Transcript:\n\n{transcript}"),
])

EMPTY_RESULT = {"action_items": [], "key_decisions": [], "open_questions": []}


def _clean_json(raw: str) -> str:
    """Mistral sometimes wraps JSON in ```json fences even when told not to - strip them."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.startswith("json"):
            raw = raw[4:]
    return raw.strip()


def extract_action_items(transcript: str) -> dict:
    """Returns {"action_items": [...], "key_decisions": [...], "open_questions": [...]}"""
    llm = load_llm()
    chain = EXTRACTION_PROMPT | llm
    response = chain.invoke({"transcript": transcript})

    cleaned = _clean_json(response.content)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        print("extractor: model did not return valid JSON, falling back to empty result")
        print(f"raw response was: {response.content[:200]}")
        data = EMPTY_RESULT

    return {
        "action_items": data.get("action_items", []),
        "key_decisions": data.get("key_decisions", []),
        "open_questions": data.get("open_questions", []),
    }