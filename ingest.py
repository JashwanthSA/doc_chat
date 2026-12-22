import json
import argparse
from pathlib import Path
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

DEFAULT_INDEX = "doc_chat"
EMBEDDING_MODEL = "all-mpnet-base-v2"


def get_chromadb_client():
    return chromadb.PersistentClient(path=".chroma")

def get_chromadb_index(index_name: str = DEFAULT_INDEX):
    embedding_fn = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
    return get_chromadb_client().get_or_create_collection(
        name=index_name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

def get_all_indices():
    """Return list of {name, count} for every ChromaDB index."""
    return [{"name": c.name, "count": c.count()} for c in get_chromadb_client().list_collections()]

def combine_for_embedding(entry):
    """Combine content with optional picture descriptions for richer embeddings."""
    parts = []
    content = entry.get("content", "")
    if content and content.strip():
        parts.append(content.strip())
    picture_desc = entry.get("picture_description")
    if picture_desc:
        if isinstance(picture_desc, list):
            for desc in picture_desc:
                if desc:
                    parts.append(f"Image/Diagram: {desc}")
        elif isinstance(picture_desc, str) and picture_desc.strip():
            parts.append(f"Image/Diagram: {picture_desc}")
    return "\n\n".join(parts) if parts else ""

def ingest_chunks(jsonl_path: str, index_name: str = DEFAULT_INDEX) -> int:
    """Read a JSONL chunks file and upsert into a ChromaDB index. Returns ingested count."""
    with open(jsonl_path, "r", encoding="utf-8") as f:
        entries = [json.loads(line.strip()) for line in f if line.strip()]

    if not entries:
        print(f"⚠️  No entries found in {jsonl_path}")
        return 0

    index = get_chromadb_index(index_name)
    batch_size = 100
    ingested_count = 0

    print(f"🔄 Ingesting {len(entries)} chunks from {jsonl_path} into index '{index_name}'...")
    for i in range(0, len(entries), batch_size):
        batch = entries[i : i + batch_size]
        ids, documents, metadatas = [], [], []

        for record in batch:
            doc_text = combine_for_embedding(record)
            if not doc_text:
                continue

            pic_desc = record.get("picture_description", [])
            pic_desc_str = json.dumps(pic_desc, ensure_ascii=False) if isinstance(pic_desc, list) else str(pic_desc or "[]")

            ids.append(record["id"])
            documents.append(doc_text)
            metadatas.append({
                "source_filename": record.get("source_filename", ""),
                "page_number": record.get("page_number", 0),
                "picture_description": pic_desc_str,
            })

        if ids:
            index.upsert(ids=ids, documents=documents, metadatas=metadatas)
            ingested_count += len(ids)
            print(f"  ✅ Ingested {min(i + batch_size, len(entries))}/{len(entries)} chunks...")

    print(f"✅ Total {ingested_count} chunks ingested from {jsonl_path}")
    return ingested_count

def ingest_path(target_path: str, index_name: str = DEFAULT_INDEX) -> int:
    """Ingest a single JSONL file or all JSONL files in a folder."""
    p = Path(target_path)
    total = 0
    if p.is_file() and p.suffix == ".jsonl":
        total += ingest_chunks(str(p), index_name)
    elif p.is_dir():
        jsonl_files = sorted(p.glob("*.jsonl"))
        if not jsonl_files:
            print(f"⚠️  No .jsonl files found in {target_path}")
            return 0
        for jsonl_file in jsonl_files:
            total += ingest_chunks(str(jsonl_file), index_name)
    else:
        print(f"❌ Invalid path: {target_path} (must be a .jsonl file or a directory)")
        return 0
    return total

def show_index_info():
    """Print stats for all indices."""
    indices = get_all_indices()
    if not indices:
        print("📊 No indices found.")
        print(f"   Embedding:  {EMBEDDING_MODEL}")
        return
    print(f"📊 Indices ({len(indices)})  |  Embedding: {EMBEDDING_MODEL}")
    for info in indices:
        index = get_chromadb_index(info["name"])
        print(f"\n   [{info['name']}]  {info['count']} chunks")
        if info["count"] > 0:
            sample = index.peek(limit=5)
            sources = {m["source_filename"] for m in sample.get("metadatas", []) if m and m.get("source_filename")}
            if sources:
                print(f"      Sources (sample): {', '.join(sorted(sources))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ingest JSONL chunks into ChromaDB",
        usage="python ingest.py <path> [options]\n       python ingest.py --info",
    )
    parser.add_argument("path", nargs="?", help="Path to a .jsonl file or folder containing .jsonl files")
    parser.add_argument("--info", action="store_true", help="Show index info (doc count, sources)")
    parser.add_argument("--index-name", default=DEFAULT_INDEX, help=f"Index name (default: {DEFAULT_INDEX})")
    args = parser.parse_args()

    if args.info:
        show_index_info()
    elif args.path:
        ingest_path(args.path, index_name=args.index_name)
    else:
        parser.print_help()
