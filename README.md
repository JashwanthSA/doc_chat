```
       __                    __          __
  ____/ /___  _____    _____/ /_  ____ _/ /_
 / __  / __ \/ ___/   / ___/ __ \/ __ `/ __/
/ /_/ / /_/ / /__    / /__/ / / / /_/ / /_
\__,_/\____/\___/____\___/_/ /_/\__,_/\__/
               /_____/
```

**Your local RAG assistant** — Ingest documents, ask questions, get answers with source citations. All from the terminal.

---

## Overview

doc_chat is a local-first RAG (Retrieval-Augmented Generation) CLI tool that lets you:

1. **Ingest** PDF, DOCX, and PPTX documents — parsed into semantic chunks with optional image/diagram descriptions
2. **Query** your documents using natural language — with LLM responses, source citations, and per-chat memory
3. **Manage chats** — multiple named chats mapped to indices, with LLM-managed conversation memory
4. **Interact** via a terminal UI with slash commands

Everything runs locally (embeddings, vector DB) except the LLM calls which go through LiteLLM to your chosen provider.

**Note:** PPTX files are processed via a Windows-only pipeline that renders slides using PowerPoint (comtypes) and leverages a vision LLM for slide understanding, unlike other document types which use standard Docling-based parsing.

---

## Key Technologies

| Component | Package | Purpose |
|---|---|---|
| Document Parsing | [Docling](https://github.com/DS4SD/docling) | Parse PDF, DOCX, PPTX into structured chunks with headings, tables, and images |
| Vector Database | [ChromaDB](https://www.trychroma.com/) | Local persistent vector store (stored at `.chroma/`) — each store is called an **index** |
| Embeddings | [sentence-transformers](https://www.sbert.net/) | `all-mpnet-base-v2` — 768-dim general-purpose embeddings |
| Image Classification | [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) | `openai/clip-vit-base-patch32` — zero-shot classification to detect graphs/diagrams |
| Image Description | [LiteLLM](https://docs.litellm.ai/) | Vision-capable LLM for describing charts, diagrams, and slides |
| RAG Agent | [LangChain](https://python.langchain.com/) + [LiteLLM](https://docs.litellm.ai/) | Structured query output (response + refreshed memory) |
| Terminal UI | [Rich](https://rich.readthedocs.io/) + [prompt_toolkit](https://python-prompt-toolkit.readthedocs.io/) + [pyfiglet](https://github.com/pwaller/pyfiglet) | Styled output, spinners, input history, ASCII art banner |

### Models Used

| Model | Role |
|---|---|
| `sentence-transformers/all-mpnet-base-v2` | Embedding model for chunking and vector search |
| `openai/clip-vit-base-patch32` | Image classification (graph/diagram vs decorative) |
| Configurable via `LITELLM_MODEL` | LLM for RAG query responses + memory updates |
| Configurable via `LITELLM_VLM_MODEL` | Vision LLM for image/slide descriptions during ingestion |

---

## Setup

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (recommended package manager)
- An LLM API key (OpenAI, Azure, Anthropic, or local Ollama)

### Installation

```bash
# Clone the repository
git clone https://github.com/JashwanthSA/doc_chat.git

# Create virtual environment and install dependencies
uv venv
uv pip install -e .

# Create your .env file from the template
cp .env.example .env
```

### Configure `.env`

Edit `.env` with your LLM provider credentials:

```env
# LLM for querying (any LiteLLM-supported model)
LITELLM_MODEL=gpt-4o

# Vision LLM for image descriptions during ingestion
LITELLM_VLM_MODEL=gpt-4o

# Provider key (set whichever applies)
OPENAI_API_KEY=sk-...
```

See [LiteLLM Providers](https://docs.litellm.ai/docs/providers) for all supported providers (OpenAI, Azure, Anthropic, Ollama, etc.).

---

## Usage

### Start the TUI

```bash
python main.py
```

This launches the interactive terminal interface. On startup a default chat (`doc_chat`) mapped to the default index (`doc_chat`) is created if needed, and `doc_chat_memory.json` is created/updated.

```
       __                    __          __
  ____/ /___  _____    _____/ /_  ____ _/ /_
 / __  / __ \/ ___/   / ___/ __ \/ __ `/ __/
/ /_/ / /_/ / /__    / /__/ / / / /_/ / /_
\__,_/\____/\___/____\___/_/ /_/\__,_/\__/
               /_____/

  Your local RAG assistant  v0.1.0
  Indices: doc_chat (42)  |  Embedding: all-mpnet-base-v2
  Chat: doc_chat (35132458-7d73-44b1-ba93-1182fd106009) → index: doc_chat

doc_chat ❯
```

### Commands

| Command | Description |
|---|---|
| `/ingest <filepath>` | Ingest a single document (PDF, DOCX, PPTX) end-to-end |
| `/ingest-all <folder>` | Ingest all supported documents in a folder |
| `/chat new <name>` | Create a chat (optional: `--index-name`, default `doc_chat`) |
| `/chat switch <id>` | Switch to a chat by id |
| `/chat delete <id>` | Delete a chat by id |
| `/info` | Show stats for all indices (chunk counts, sample sources) |
| `/clear` | Clear memory for the **current** chat only |
| `/help` | Show available commands |
| `/quit` | Exit (or `Ctrl+C`) |

Any other input is treated as a natural language query.

Chat **id** (UUID) is the unique identifier — names may be duplicated. The banner and `/chat new` output show the id so you can switch or delete later.

### Ingest Options

Both `/ingest` and `/ingest-all` support:

```
--output-path <dir>        Directory to save generated JSONL chunks (default: chunks)
--describe-images yes|no   Whether to describe images/diagrams using VLM (default: yes)
--index-name <name>        Target ChromaDB index (default: doc_chat)
```

#### Examples

```
doc_chat ❯ /ingest raw/paper.pdf --index-name papers
doc_chat ❯ /ingest raw/presentation.pptx --describe-images no
doc_chat ❯ /ingest-all raw/ --output-path chunks --describe-images yes
```

### Chats

```
doc_chat ❯ /chat new research --index-name papers
Created chat research (a1b2c3d4-...) → index papers

research ❯ /chat switch 35132458-7d73-44b1-ba93-1182fd106009
Switched to doc_chat (35132458-...) → index doc_chat

doc_chat ❯ /chat delete a1b2c3d4-...
Deleted chat research (a1b2c3d4-...). Now on doc_chat (...).
```

### Querying

Simply type your question:

```
doc_chat ❯ Explain encoder and decoder stacks in transformer model architecture.

The encoder and decoder stacks are comprised of...

Sources:
  • attention-is-all-you-need (p. 2)
  • attention-is-all-you-need (p. 3)
```

Each query runs a single structured LLM call that returns both the assistant reply and an updated conversation memory. Source citations are shown after the response.

### Conversation Memory

Memory is LLM-managed and stored per chat in `doc_chat_memory.json`:

```json
[
  {
    "id": "35132458-7d73-44b1-ba93-1182fd106009",
    "chat_name": "doc_chat",
    "index_name": "doc_chat",
    "memory": "- The project uses transformers.\n- Focus is on encoder/decoder stacks."
  },
  {
    "id": "a1b2c3d4-...",
    "chat_name": "research",
    "index_name": "papers",
    "memory": ""
  }
]
```

- Memory is a concise bullet list of facts worth retaining — **not** a transcript
- Each turn **replaces** memory with a refreshed, consolidated version (no blind append)
- Inputs to the LLM: existing memory + retrieved chunks + new user query
- `/clear` empties memory for the current chat only

### Standalone Ingestion (without TUI)

You can also ingest pre-generated JSONL chunk files directly:

```bash
python ingest.py chunks/my-document.jsonl
python ingest.py chunks/                          # all JSONL files in folder
python ingest.py chunks/ --index-name papers      # target a specific index
python ingest.py --info                           # show stats for all indices
```

---

## Project Structure

```
doc_chat/
├── main.py              # TUI entry point — chats, slash commands, memory file I/O
├── ingest.py            # ChromaDB index create/ingest/info from JSONL chunks
├── query.py             # RAG query (retrieve + structured LLM response/memory)
├── generate_chunks.py   # Document parsing (Docling) → JSONL chunks
├── clip.py              # CLIP image classification + VLM descriptions
├── doc_chat_memory.json # Per-chat memory store (created at runtime)
├── pyproject.toml       # Dependencies
├── .env.example         # Environment variable template
├── .gitignore
└── README.md
```

---

## How It Works

1. **Ingestion**: Document → Docling parses into structured chunks → CLIP classifies images → VLM describes diagrams → Chunks saved as JSONL → Embedded with `all-mpnet-base-v2` and stored in a named ChromaDB **index**
2. **Querying**: User question → Embedded and searched against the current chat's index → Top-k chunks retrieved → Single structured LLM call returns answer + refreshed memory → Answer and sources printed to the terminal
3. **Memory & chats**: Each chat has a UUID, display name, bound index, and bullet-point memory in `doc_chat_memory.json`. The LLM consolidates memory each turn; `/clear` resets the current chat's memory only
