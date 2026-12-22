import asyncio
import json
import os
import shlex
import uuid
import pyfiglet
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from prompt_toolkit import PromptSession
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.formatted_text import HTML

from ingest import ingest_path, show_index_info, get_all_indices, DEFAULT_INDEX, EMBEDDING_MODEL
from generate_chunks import get_converter, process_document_to_chunks
from query import query_rag
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer

console = Console()
VERSION = "0.1.1"
MEMORY_FILE = "doc_chat_memory.json"
DEFAULT_CHAT = "doc_chat"

tokenizer = HuggingFaceTokenizer(
    tokenizer=AutoTokenizer.from_pretrained("sentence-transformers/all-mpnet-base-v2")
)

# Runtime chat state
chats: list[dict] = []
current: dict = {}


def load_chats() -> list[dict]:
    if not os.path.exists(MEMORY_FILE):
        return []
    with open(MEMORY_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def save_chats():
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(chats, f, indent=2, ensure_ascii=False)

def find_chat(chat_id: str):
    return next((c for c in chats if c["id"] == chat_id), None)

def ensure_default_chat():
    global chats, current
    chats = load_chats()
    if not chats:
        chats.append({
            "id": str(uuid.uuid4()),
            "chat_name": DEFAULT_CHAT,
            "index_name": DEFAULT_INDEX,
            "memory": "",
        })
        save_chats()
    current = chats[0]

def parse_flags(parts: list[str], defaults: dict) -> tuple[list[str], dict]:
    """Split positional args from --key value flags. Mutates nothing; returns (positionals, flags)."""
    flags = dict(defaults)
    positionals = []
    i = 0
    while i < len(parts):
        if parts[i].startswith("--") and i + 1 < len(parts):
            key = parts[i][2:].replace("-", "_")
            flags[key] = parts[i + 1]
            i += 2
        else:
            positionals.append(parts[i])
            i += 1
    return positionals, flags

def print_banner():
    logo = pyfiglet.figlet_format("doc_chat", font="slant")
    console.print(Text(logo, style="bold cyan"), end="")
    console.print(f"  Your local RAG assistant  [dim]v{VERSION}[/dim]")
    indices = get_all_indices()
    if indices:
        parts = [f"[bold]{i['name']}[/bold] ({i['count']})" for i in indices]
        console.print(f"  Indices: {', '.join(parts)}  |  Embedding: [dim]{EMBEDDING_MODEL}[/dim]")
    else:
        console.print(f"  Indices: [dim]none[/dim]  |  Embedding: [dim]{EMBEDDING_MODEL}[/dim]")
    console.print(
        f"  Chat: [bold]{current['chat_name']}[/bold] [dim]({current['id']})[/dim] → index: [bold]{current['index_name']}[/bold]"
    )
    console.print()

def print_help():
    help_text = """[bold]Available commands:[/bold]

  [cyan]/ingest <filepath>[/cyan]   Ingest a document (PDF, DOCX, PPTX) end-to-end
                         Options: --output-path <dir>  (default: chunks)
                                  --describe-images yes|no  (default: yes)
                                  --index-name <name>  (default: doc_chat)
  [cyan]/ingest-all <folder>[/cyan]  Ingest all documents in a folder end-to-end
                         Options: same as /ingest
  [cyan]/chat new <name>[/cyan]      Create a chat (optional: --index-name <name>)
  [cyan]/chat switch <id>[/cyan]     Switch to a chat by id
  [cyan]/chat delete <id>[/cyan]     Delete a chat by id
  [cyan]/info[/cyan]                Show stats for all indices
  [cyan]/clear[/cyan]               Clear memory for the current chat
  [cyan]/help[/cyan]                Show this help message
  [cyan]/quit[/cyan]                Exit (or Ctrl+C)

  Anything else is treated as a query to the RAG agent."""
    console.print(Panel(help_text, title="Help", border_style="dim"))

def handle_ingest(args_str: str):
    try:
        parts = shlex.split(args_str)
    except ValueError:
        parts = args_str.split()

    positionals, flags = parse_flags(
        parts, {"output_path": "chunks", "describe_images": "yes", "index_name": DEFAULT_INDEX}
    )
    if not positionals:
        console.print(
            "[red]Usage: /ingest <filepath> [--output-path <dir>] [--describe-images yes|no] [--index-name <name>][/red]"
        )
        return

    input_path, output_path = positionals[0], flags["output_path"]
    describe_images, index_name = flags["describe_images"].lower(), flags["index_name"]

    if not os.path.exists(input_path):
        console.print(f"[red]File not found: {input_path}[/red]")
        return

    console.print(f"[cyan]Step 1/2:[/cyan] Generating chunks from [bold]{input_path}[/bold]...")
    try:
        converter = get_converter(describe_images=(describe_images == "yes"))
        if describe_images == "yes":
            from clip import init_clip_model, init_vlm_model

            clip_model, clip_processor, device = init_clip_model()
            vlm_model = init_vlm_model()
            jsonl_path = process_document_to_chunks(
                input_path, output_path, converter, tokenizer,
                clip_model, clip_processor, device, vlm_model=vlm_model, describe_images=True,
            )
        else:
            jsonl_path = process_document_to_chunks(
                input_path, output_path, converter, tokenizer,
                None, None, None, describe_images=False,
            )
        console.print(f"  ✅ Chunks generated: [bold]{jsonl_path}[/bold]")
    except Exception as e:
        console.print(f"[red]Error generating chunks: {e}[/red]")
        return

    console.print(f"[cyan]Step 2/2:[/cyan] Ingesting into index [bold]{index_name}[/bold]...")
    try:
        count = ingest_path(jsonl_path, index_name=index_name)
        console.print(f"  ✅ {count} chunks ingested into index [bold]{index_name}[/bold]")
    except Exception as e:
        console.print(f"[red]Error ingesting chunks: {e}[/red]")


def handle_ingest_all(args_str: str):
    from pathlib import Path

    try:
        parts = shlex.split(args_str)
    except ValueError:
        parts = args_str.split()

    positionals, flags = parse_flags(
        parts, {"output_path": "chunks", "describe_images": "yes", "index_name": DEFAULT_INDEX}
    )
    if not positionals:
        console.print(
            "[red]Usage: /ingest-all <folder> [--output-path <dir>] [--describe-images yes|no] [--index-name <name>][/red]"
        )
        return

    folder_path, output_path = positionals[0], flags["output_path"]
    describe_images, index_name = flags["describe_images"].lower(), flags["index_name"]

    if not os.path.isdir(folder_path):
        console.print(f"[red]Not a valid folder: {folder_path}[/red]")
        return

    files = sorted(
        p for p in Path(folder_path).iterdir()
        if p.is_file() and p.suffix.lower() in {".pdf", ".docx", ".pptx"}
    )
    if not files:
        console.print(f"[yellow]No supported documents (PDF, DOCX, PPTX) found in {folder_path}[/yellow]")
        return

    console.print(f"Found [bold]{len(files)}[/bold] document(s) → index [bold]{index_name}[/bold]")
    converter = get_converter(describe_images=(describe_images == "yes"))
    clip_model = clip_processor = device = vlm_model = None
    if describe_images == "yes":
        from clip import init_clip_model, init_vlm_model

        clip_model, clip_processor, device = init_clip_model()
        vlm_model = init_vlm_model()

    total_ingested = 0
    for idx, filepath in enumerate(files, 1):
        console.print(f"[bold]\n[{idx}/{len(files)}][/bold] Processing [cyan]{filepath.name}[/cyan]...")
        try:
            kwargs = dict(
                clip_model=clip_model, clip_processor=clip_processor, device=device,
                vlm_model=vlm_model, describe_images=(describe_images == "yes"),
            ) if describe_images == "yes" else dict(
                clip_model=None, clip_processor=None, device=None, describe_images=False,
            )
            jsonl_path = process_document_to_chunks(
                str(filepath), output_path, converter, tokenizer, **kwargs
            )
            count = ingest_path(jsonl_path, index_name=index_name)
            total_ingested += count
            console.print(f"  ✅ {count} chunks ingested")
        except Exception as e:
            console.print(f"  [red]Error: {e}[/red]")

    console.print(
        f"\n✅ Done! Total [bold]{total_ingested}[/bold] chunks ingested into [bold]{index_name}[/bold]."
    )

def handle_chat(args_str: str):
    global current
    try:
        parts = shlex.split(args_str)
    except ValueError:
        parts = args_str.split()

    if not parts:
        console.print("[red]Usage: /chat new <name> [--index-name <name>] | /chat switch|delete <id>[/red]")
        return

    action = parts[0].lower()
    positionals, flags = parse_flags(parts[1:], {"index_name": DEFAULT_INDEX})
    if not positionals:
        console.print("[red]Usage: /chat new <name> [--index-name <name>] | /chat switch|delete <id>[/red]")
        return
    arg = positionals[0]

    if action == "new":
        current = {
            "id": str(uuid.uuid4()),
            "chat_name": arg,
            "index_name": flags["index_name"],
            "memory": "",
        }
        chats.append(current)
        save_chats()
        console.print(
            f"[dim]Created chat [bold]{current['chat_name']}[/bold] "
            f"[dim]({current['id']})[/dim] → index [bold]{current['index_name']}[/bold][/dim]"
        )

    elif action == "switch":
        found = find_chat(arg)
        if not found:
            console.print(f"[red]Chat id '{arg}' not found.[/red]")
            return
        current = found
        console.print(
            f"[dim]Switched to [bold]{current['chat_name']}[/bold] "
            f"[dim]({current['id']})[/dim] → index [bold]{current['index_name']}[/bold][/dim]"
        )

    elif action == "delete":
        found = find_chat(arg)
        if not found:
            console.print(f"[red]Chat id '{arg}' not found.[/red]")
            return
        was_current = current["id"] == found["id"]
        chats.remove(found)
        if was_current:
            if not chats:
                chats.append({
                    "id": str(uuid.uuid4()),
                    "chat_name": DEFAULT_CHAT,
                    "index_name": DEFAULT_INDEX,
                    "memory": "",
                })
            current = chats[0]
        save_chats()
        console.print(
            f"[dim]Deleted chat [bold]{found['chat_name']}[/bold] ({arg}). "
            f"Now on [bold]{current['chat_name']}[/bold] ({current['id']}).[/dim]"
        )

    else:
        console.print(f"[red]Unknown action: {action}. Use new, switch, or delete.[/red]")

async def handle_query(question: str):
    try:
        with console.status("[bold cyan]Thinking...", spinner="dots"):
            result = await query_rag(
                question,
                index_name=current["index_name"],
                memory=current.get("memory", ""),
            )
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        return

    console.print()
    console.print(result["response"], highlight=False)
    console.print()

    sources = result["sources"]
    if sources:
        seen, source_parts = set(), []
        for s in sources:
            key = (s["source_filename"], s["page_number"])
            if key not in seen:
                seen.add(key)
                source_parts.append(f"  • {s['source_filename']} (p. {s['page_number']})")
        if source_parts:
            console.print("[dim]Sources:[/dim]")
            for part in source_parts:
                console.print(f"[dim]{part}[/dim]")
        console.print()

    current["memory"] = result["memory"]
    save_chats()

async def main_loop():
    ensure_default_chat()
    print_banner()
    prompt_session = PromptSession(history=InMemoryHistory())

    while True:
        try:
            user_input = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: prompt_session.prompt(
                    HTML(
                        f'<style fg="ansibrightcyan" bg="" bold="true">{current["chat_name"]}</style> '
                        f'<style fg="ansibrightcyan">❯</style> '
                    )
                ),
            )
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break

        user_input = user_input.strip()
        if not user_input:
            continue

        if user_input.startswith("/"):
            cmd_parts = user_input.split(None, 1)
            cmd = cmd_parts[0].lower()
            cmd_args = cmd_parts[1] if len(cmd_parts) > 1 else ""

            if cmd in ("/quit", "/exit"):
                console.print("[dim]Goodbye![/dim]")
                break
            elif cmd == "/help":
                print_help()
            elif cmd == "/info":
                show_index_info()
            elif cmd == "/clear":
                current["memory"] = ""
                save_chats()
                console.print("[dim]Memory cleared for current chat.[/dim]")
            elif cmd == "/chat":
                handle_chat(cmd_args)
            elif cmd == "/ingest":
                handle_ingest(cmd_args)
            elif cmd == "/ingest-all":
                handle_ingest_all(cmd_args)
            else:
                console.print(
                    f"[red]Unknown command: {cmd}[/red]. Type [cyan]/help[/cyan] for available commands."
                )
        else:
            await handle_query(user_input)


if __name__ == "__main__":
    try:
        asyncio.run(main_loop())
    except KeyboardInterrupt:
        console.print("\n[dim]Goodbye![/dim]")