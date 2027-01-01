"""Verify all services configured in .env for Code Assistant."""

import os
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table


def _load_project_env() -> Path:
    env_path = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(dotenv_path=env_path, override=False)
    return env_path


def check_ollama_llm() -> tuple[str, str]:
    from openai import OpenAI

    base_url = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    api_key = os.getenv("OPENAI_API_KEY", "ollama")
    model = os.getenv("LLM_MODEL", "qwen2.5:3b")
    try:
        client = OpenAI(base_url=base_url, api_key=api_key)
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with just: OK"}],
            max_tokens=16,
        )
        reply = (resp.choices[0].message.content or "").strip()
        return "[green]READY[/green]", f"{model} -> {reply[:40] or 'responded'}"
    except Exception as exc:
        return "[red]FAILED[/red]", str(exc)[:80]


def check_chromadb_and_embeddings() -> tuple[str, str]:
    import chromadb
    from openai import OpenAI

    base_url = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    api_key = os.getenv("OPENAI_API_KEY", "ollama")
    embed_model = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    persist_dir = os.getenv("CHROMA_PERSIST_DIR", ".chromadb/")
    collection_name = os.getenv("CHROMA_COLLECTION", "codebase")

    try:
        client = OpenAI(base_url=base_url, api_key=api_key)
        emb_resp = client.embeddings.create(model=embed_model, input="hello code assistant")
        vector = emb_resp.data[0].embedding

        chroma_client = chromadb.PersistentClient(path=persist_dir)
        col = chroma_client.get_or_create_collection(name=collection_name)
        col.upsert(
            ids=["healthcheck_1"],
            embeddings=[vector],
            documents=["ChromaDB healthcheck document"],
        )
        res = col.query(query_embeddings=[vector], n_results=1)
        count = col.count()
        return (
            "[green]READY[/green]",
            f"{embed_model} (dim={len(vector)}) + Chroma '{collection_name}' ({count} docs, hit={res['ids'][0]})",
        )
    except Exception as exc:
        return "[red]FAILED[/red]", str(exc)[:80]


def check_qdrant() -> tuple[str, str]:
    from qdrant_client import QdrantClient

    url = os.getenv("QDRANT_URL", "").strip() or "http://localhost:6333"
    api_key = os.getenv("QDRANT_API_KEY", "").strip() or None
    collection_name = os.getenv("QDRANT_COLLECTION", "codebase")
    try:
        client = QdrantClient(url=url, api_key=api_key, timeout=3, check_compatibility=False)
        cols = [c.name for c in client.get_collections().collections]
        return "[green]READY[/green]", f"{url} (collections={cols or ['none']}, target='{collection_name}')"
    except Exception as exc:
        msg = str(exc)
        if "Connection" in type(exc).__name__ or "refused" in msg.lower() or "6333" in msg:
            return (
                "[yellow]STOPPED[/yellow]",
                f"{url} offline -> open Docker Desktop & run: docker compose up -d qdrant",
            )
        return "[red]FAILED[/red]", msg[:80]


def check_elasticsearch() -> tuple[str, str]:
    from elasticsearch import Elasticsearch

    url = os.getenv("ELASTICSEARCH_URL", "http://localhost:9200")
    index_name = os.getenv("ELASTICSEARCH_INDEX", "codebase")
    try:
        es = Elasticsearch(url, request_timeout=3)
        info = es.info()
        return "[green]READY[/green]", f"{url} (v{info['version']['number']}, index='{index_name}')"
    except Exception as exc:
        msg = str(exc)
        if "Connection" in type(exc).__name__ or "refused" in msg.lower():
            return "[yellow]STOPPED[/yellow]", f"{url} offline -> open Docker Desktop & run: docker compose up -d"
        return "[red]FAILED[/red]", msg[:80]


def check_neo4j() -> tuple[str, str]:
    from neo4j import GraphDatabase

    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USERNAME", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "codeassistant123")
    try:
        with GraphDatabase.driver(uri, auth=(user, password), connection_timeout=3) as driver:
            driver.verify_connectivity()
        return "[green]READY[/green]", f"{uri} connected (user='{user}')"
    except Exception:
        return "[yellow]STOPPED[/yellow]", f"{uri} offline -> open Docker Desktop & run: docker compose up -d"


def check_langsmith() -> tuple[str, str]:
    tracing = os.getenv("LANGSMITH_TRACING", "false").strip('"').lower()
    endpoint = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com").strip()
    api_key = os.getenv("LANGSMITH_API_KEY", "").strip()
    if not api_key:
        return (
            "[yellow]NEEDS KEY[/yellow]",
            "Get free key at https://smith.langchain.com & set LANGSMITH_API_KEY in .env",
        )
    try:
        from langsmith import Client

        client = Client(api_url=endpoint, api_key=api_key)
        projects = list(client.list_projects(limit=1))
        return "[green]READY[/green]", f"tracing={tracing}, {endpoint} ({len(projects)} project check OK)"
    except Exception as exc:
        return "[red]FAILED[/red]", str(exc)[:80]


def main() -> None:
    console = Console()
    env_path = _load_project_env()

    table = Table(title=f"Code Assistant Stack Status ({env_path.name})")
    table.add_column("Service", style="bold cyan")
    table.add_column("Status")
    table.add_column("Details")

    checks = [
        ("Ollama LLM", check_ollama_llm),
        ("ChromaDB + Embeddings", check_chromadb_and_embeddings),
        ("Qdrant", check_qdrant),
        ("Elasticsearch", check_elasticsearch),
        ("Neo4j", check_neo4j),
        ("LangSmith", check_langsmith),
    ]
    for name, fn in checks:
        status, details = fn()
        table.add_row(name, status, details)

    console.print(table)


if __name__ == "__main__":
    main()
