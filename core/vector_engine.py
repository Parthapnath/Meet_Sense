import os
from typing import Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PERSIST_ROOT = "vector_db"

_embeddings = None


def load_embeddings():
    global _embeddings
    if _embeddings is None:
        print("loading embedding model ...")
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
        )
    return _embeddings


def _collection_path(video_id: str, persist_root: str = PERSIST_ROOT) -> str:
    return os.path.join(persist_root, video_id)


def load_vector_store(video_id: str, persist_root: str = PERSIST_ROOT) -> Optional[Chroma]:
    """Load a previously built store for this video, or None if it hasn't been built yet.
    Call this BEFORE build_vector_store so re-analysing the same video doesn't re-embed
    everything (report flagged this as the app's main inefficiency - see Q10)."""
    path = _collection_path(video_id, persist_root)
    if not os.path.isdir(path):
        return None
    print(f"found existing vector store for {video_id}, loading it")
    return Chroma(persist_directory=path, embedding_function=load_embeddings())


def build_vector_store(transcript: str, video_id: str, persist_root: str = PERSIST_ROOT) -> Chroma:
    """Split the transcript into chunks, embed them, and persist under a folder keyed
    by video_id."""
    path = _collection_path(video_id, persist_root)

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_text(transcript)

    print(f"embedding {len(chunks)} chunks ...")
    vector_store = Chroma.from_texts(
        texts=chunks,
        embedding=load_embeddings(),
        persist_directory=path,
    )
    return vector_store


def get_retriever(vector_store: Chroma, k: int = 4):
    """NOTE: vector_store is required here on purpose - the reference project's
    get_retriever() didn't take one and load_rag_chain() called it with no arguments,
    which is a latent TypeError (report Q15)."""
    return vector_store.as_retriever(search_kwargs={"k": k})
