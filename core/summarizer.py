import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

_llm = None


def load_llm():
    """Cached Mistral client, same pattern as transcriber.py's load_model()."""
    global _llm
    if _llm is None:
        print("loading Groq LLM for summarization ...")
        _llm = ChatGroq(
            model="openai/gpt-oss-120b",
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0.3,
        )
    return _llm


TITLE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You write short, descriptive titles for meeting/video transcripts. "
     "Respond with ONLY the title - no quotes, no trailing punctuation, max 8 words."),
    ("human", "Transcript:\n\n{transcript}\n\nTitle:"),
])

SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert meeting summarizer. Read the transcript and write a clear, "
     "well-structured summary in 4-6 sentences covering what was discussed and any "
     "conclusions reached. Only use information present in the transcript."),
    ("human", "Transcript:\n\n{transcript}\n\nSummary:"),
])

# mistral-small has a large context window, but for very long meetings (2hr+) a single
# call can still get slow/expensive. If you hit that, switch this to a map-reduce
# summary (summarize each chunk, then summarize the summaries) - see report Q12.
MAX_TRANSCRIPT_CHARS = 40000


def _truncate(transcript: str) -> str:
    if len(transcript) > MAX_TRANSCRIPT_CHARS:
        print(f"summarizer: transcript is {len(transcript)} chars, truncating to {MAX_TRANSCRIPT_CHARS}")
        return transcript[:MAX_TRANSCRIPT_CHARS]
    return transcript


def generate_title(transcript: str) -> str:
    llm = load_llm()
    chain = TITLE_PROMPT | llm
    # title only needs the opening of the conversation, not the whole thing
    response = chain.invoke({"transcript": transcript[:4000]})
    return response.content.strip()


def generate_summary(transcript: str) -> str:
    llm = load_llm()
    chain = SUMMARY_PROMPT | llm
    response = chain.invoke({"transcript": _truncate(transcript)})
    return response.content.strip()