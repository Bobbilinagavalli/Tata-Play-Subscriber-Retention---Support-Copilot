from pathlib import Path
from typing import cast

import chromadb
from chromadb.api.types import Embeddable, EmbeddingFunction
from chromadb.utils import embedding_functions
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from llm_client import prompt_to_llm


POLICY_DIR = Path("data") / "policies"
FALLBACK_ANSWER = "I don't have enough information to answer that."
SIMILARITY_THRESHOLD = 0.32
client = None
collection: chromadb.Collection | None = None
embedding_function: (
    embedding_functions.SentenceTransformerEmbeddingFunction | None
) = None


def chunk_text(text, size=400, overlap=60):
    """Split text into fixed-width overlapping chunks using the specified starts."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > overlap >= 0")
    chunks = []
    step = size - overlap
    for start in range(0, len(text), step):
        if start + overlap >= len(text):
            break
        chunks.append(text[start : start + size])
    return chunks


def build_collection(size=400, overlap=60) -> chromadb.Collection:
    """Build an in-memory cosine Chroma collection from the policy files."""
    global client, collection, embedding_function

    if embedding_function is None:
        embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    client = chromadb.Client()
    collection_name = f"policies-{size}-{overlap}"
    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=cast(
            EmbeddingFunction[Embeddable], embedding_function
        ),
    )

    chunk_ids = []
    documents = []
    metadatas = []
    for policy_path in sorted(POLICY_DIR.glob("*.txt")):
        policy_text = policy_path.read_text(encoding="utf-8")
        for chunk_number, chunk in enumerate(chunk_text(policy_text, size, overlap)):
            chunk_ids.append(f"{policy_path.name}::{chunk_number}")
            documents.append(chunk)
            metadatas.append({"source": policy_path.name, "chunk": chunk_number})
    if not documents:
        raise ValueError(f"No policy chunks were created from {POLICY_DIR}")
    collection.add(ids=chunk_ids, documents=documents, metadatas=metadatas)
    return collection


def retrieve(query, k=3):
    """Return the nearest policy chunks with source, cosine similarity, and text."""
    if k <= 0:
        raise ValueError("k must be positive")
    active_collection = collection
    if active_collection is None:
        active_collection = build_collection()

    results = active_collection.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    metadatas = results["metadatas"]
    documents = results["documents"]
    distances = results["distances"]
    if metadatas is None or documents is None or distances is None:
        raise ValueError("Chroma returned incomplete retrieval results")
    if not metadatas or not documents or not distances:
        return []

    retrieved = []
    for metadata, document, distance in zip(
        metadatas[0],
        documents[0],
        distances[0],
    ):
        if metadata is None or document is None or distance is None:
            continue
        retrieved.append(
            {
                "source": metadata["source"],
                "chunk": metadata["chunk"],
                "similarity": 1.0 - float(distance),
                "text": document,
            }
        )
    return retrieved


def format_context(results):
    """Format retrieved chunks with their source filenames for grounded prompts."""
    return "\n\n".join(
        f"[{result['source']}]\n{result['text']}" for result in results
    )


def answer(question):
    """Answer from the top retrieved chunks or return the exact low-score fallback."""
    results = retrieve(question, k=3)
    sources = [
        {
            "source": result["source"],
            "chunk": result["chunk"],
            "similarity": result["similarity"],
        }
        for result in results
    ]
    if not results or results[0]["similarity"] < SIMILARITY_THRESHOLD:
        return FALLBACK_ANSWER, sources

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "POLICY ASSISTANT. Answer using only the context below. "
                "If the context does not contain enough information, say: "
                f"{FALLBACK_ANSWER}",
            ),
            ("human", "{request}"),
        ]
    )
    request = (
        f"CONTEXT:\n{format_context(results)}\n"
        f"QUESTION:\n{question}"
    )
    chain = prompt | prompt_to_llm | StrOutputParser()
    return chain.invoke({"request": request}), sources
