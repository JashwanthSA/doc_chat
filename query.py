import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_litellm import ChatLiteLLM
from ingest import get_chromadb_index, DEFAULT_INDEX

load_dotenv()

OUTPUT_SCHEMA = {
    "title": "ChatOutput",
    "description": "Assistant reply and refreshed conversation memory",
    "type": "object",
    "properties": {
        "response": {
            "type": "string",
            "description": "The assistant's answer to the user query",
        },
        "memory": {
            "type": "string",
            "description": (
                "Refreshed conversation memory as bullet points. "
                "Replace the prior memory with a consolidated version — do not append blindly. "
                "Concise facts worth retaining, not a transcript."
            ),
        },
    },
    "required": ["response", "memory"],
    "additionalProperties": False
}

SYSTEM_PROMPT = """You are a helpful document assistant. Answer questions based on the provided context from the user's documents.

Rules:
- Answer ONLY based on the provided context. If the context does not contain the answer, say so clearly.
- Cite the source filename and page number when referencing information.
- Be concise and direct.
- If the user asks something conversational (greetings, etc.), respond naturally without requiring context.

You must also return an updated conversation memory that REPLACES the existing memory.
Memory rules:
- Bullet points only (e.g. "- Fact one.\\n- Fact two.")
- Concise representation of information worth retaining — NOT a conversation transcript
- Consolidate and refresh using existing memory + this exchange; do not append blindly
- Drop stale or redundant points

Existing conversation memory:
{memory}

Context from documents:
{context}"""


def get_llm(model: str | None = None, **kwargs):
    model = model or os.getenv("LITELLM_MODEL", "gpt-4o")
    return ChatLiteLLM(model=model, **kwargs)

def retrieve(query: str, index_name: str = DEFAULT_INDEX, n_results: int = 5) -> list[dict]:
    index = get_chromadb_index(index_name)
    if index.count() == 0:
        return []
    results = index.query(query_texts=[query], n_results=min(n_results, index.count()))
    return [
        {
            "id": results["ids"][0][i],
            "document": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i] if results.get("distances") else None,
        }
        for i in range(len(results["ids"][0]))
    ]

def format_context(docs: list[dict]) -> str:
    if not docs:
        return "No relevant documents found."
    parts = []
    for doc in docs:
        meta = doc["metadata"]
        parts.append(
            f"[Source: {meta.get('source_filename', 'unknown')}, Page {meta.get('page_number', '?')}]\n{doc['document']}"
        )
    return "\n\n---\n\n".join(parts)

async def query_rag(
    question: str,
    index_name: str,
    memory: str,
    model: str | None = None,
    n_results: int = 5,
) -> dict:
    """Single LLM call returning {"response", "memory", "sources"}. Memory is replaced, not appended."""
    docs = retrieve(question, index_name=index_name, n_results=n_results)
    sources = [
        {
            "source_filename": d["metadata"].get("source_filename", "unknown"),
            "page_number": d["metadata"].get("page_number", "?"),
            "distance": d.get("distance"),
        }
        for d in docs
    ]

    prompt = SYSTEM_PROMPT.format(
        memory=memory.strip() or "(empty)",
        context=format_context(docs),
    )
    llm = get_llm(model=model).with_structured_output(OUTPUT_SCHEMA)
    result = await llm.ainvoke([SystemMessage(content=prompt), HumanMessage(content=question)])
    return {
        "response": result["response"],
        "memory": result["memory"],
        "sources": sources,
    }
