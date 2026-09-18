import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from core.vector_engine import get_retriever

load_dotenv()

_llm = None


def load_llm():
    global _llm
    if _llm is None:
        print("loading Groq LLM for RAG chat ...")
        _llm = ChatGroq(
            model="openai/gpt-oss-120b",
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0.2,
        )
    return _llm


RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question using ONLY the transcript context below. "
     "If the answer isn't in the context, say you couldn't find it in the transcript - "
     "do not guess or use outside knowledge.\n\nContext:\n{context}"),
    ("human", "{question}"),
])


def _format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def load_rag_chain(vector_store, k: int = 4):
    """Build the retriever | prompt | llm | parser chain for a given vector store.
    One chain per analysed video - build it once after the vector store is ready
    and keep it in st.session_state (see main.py)."""
    retriever = get_retriever(vector_store, k=k)
    llm = load_llm()

    chain = (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )
    return chain


def ask(chain, question: str) -> str:
    return chain.invoke(question)