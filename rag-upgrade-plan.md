# RAG Library Upgrade System — Architecture & Build Plan

## Stack Overview

| Layer | Tool | Why |
|---|---|---|
| Crawling | `crawl4ai` | Async, JS-capable, free, built for LLM pipelines |
| Chunking | `langchain` text splitters | Battle-tested, markdown/code aware |
| Embeddings | `sentence-transformers` | Free, local, no API cost |
| Vector DB | `ChromaDB` | Embedded, no infra needed, persistent |
| RAG Orchestration | `LangChain` | Retrieval chains, prompt templates |
| Error Memory | Custom feedback loop → ChromaDB | Stores past failures as first-class knowledge |
| LLM Backend | Ollama (local) or Anthropic/OpenAI | Swappable |

---

## System Architecture

```
┌─────────────────────────────────────────────────────┐
│                   Knowledge Pipeline                 │
│                                                      │
│  Crawlers ──► Chunker ──► Embedder ──► ChromaDB      │
│   (docs,                                             │
│  changelogs,         ┌──────────────────────┐        │
│  GH releases)        │   Error Memory Store │        │
│                      │  (past failures +    │        │
│                      │   fixes as docs)     │        │
│                      └──────────────────────┘        │
└─────────────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────┐
│                  Upgrade Agent                       │
│                                                      │
│  User Request ──► RAG Retriever ──► LLM ──► Patch   │
│                      ▲                               │
│                      │ feedback loop                 │
│                  Error Logger                        │
└─────────────────────────────────────────────────────┘
```

---

## Project Structure

```
rag_upgrader/
├── ingestion/
│   ├── crawler.py          # Web crawling (changelogs, guides)
│   ├── chunker.py          # Text splitting strategies
│   └── embedder.py         # Embed + store into ChromaDB
├── memory/
│   └── error_store.py      # Error/fix feedback loop
├── retrieval/
│   └── retriever.py        # Hybrid search (semantic + keyword)
├── agent/
│   └── upgrade_agent.py    # RAG chain + patch generation
├── scheduler/
│   └── refresh.py          # Periodic re-crawl
├── config.py
└── main.py
```

---

## Phase 1: Crawling & Ingestion

### `ingestion/crawler.py`
```python
import asyncio
from crawl4ai import AsyncWebCrawler, CrawlerRunConfig
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator

SOURCES = {
    "rails": [
        "https://guides.rubyonrails.org/upgrading_ruby_on_rails.html",
        "https://github.com/rails/rails/releases",
    ],
    "ruby": [
        "https://www.ruby-lang.org/en/news/",
        "https://github.com/ruby/ruby/blob/master/NEWS.md",
    ],
    # Add: webpack, node, bundler, etc.
}

async def crawl_source(url: str) -> dict:
    cfg = CrawlerRunConfig(
        markdown_generator=DefaultMarkdownGenerator(
            options={"ignore_links": False}
        ),
        excluded_tags=["nav", "footer", "aside"],
        word_count_threshold=50,
    )
    async with AsyncWebCrawler() as crawler:
        result = await crawler.arun(url=url, config=cfg)
        return {
            "url": url,
            "content": result.markdown.raw_markdown,
            "metadata": {"source": url, "crawled_at": result.metadata.get("timestamp")},
        }

async def crawl_all() -> list[dict]:
    tasks = [crawl_source(url) for urls in SOURCES.values() for url in urls]
    return await asyncio.gather(*tasks)
```

---

## Phase 2: Chunking

### `ingestion/chunker.py`
```python
from langchain.text_splitter import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

def split_document(doc: dict) -> list[dict]:
    # First split by markdown headers to preserve section context
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
        strip_headers=False,
    )
    # Then recursively chunk large sections
    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", "```", " "],
    )

    header_chunks = header_splitter.split_text(doc["content"])
    final_chunks = []
    for chunk in header_chunks:
        sub_chunks = char_splitter.split_documents([chunk])
        for sc in sub_chunks:
            sc.metadata.update(doc["metadata"])
            final_chunks.append(sc)
    return final_chunks
```

---

## Phase 3: Embedding & Storage

### `ingestion/embedder.py`
```python
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from ingestion.chunker import split_document

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "upgrade_knowledge"

def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    emb_fn = SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"  # Fast + free
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=emb_fn,
        metadata={"hnsw:space": "cosine"},
    )

def ingest_documents(docs: list[dict]):
    collection = get_collection()
    for doc in docs:
        chunks = split_document(doc)
        ids, texts, metadatas = [], [], []
        for i, chunk in enumerate(chunks):
            uid = f"{doc['url']}::{i}"
            ids.append(uid)
            texts.append(chunk.page_content)
            metadatas.append(chunk.metadata)

        # Upsert so re-crawling doesn't duplicate
        collection.upsert(ids=ids, documents=texts, metadatas=metadatas)
    print(f"Ingested {len(docs)} documents into ChromaDB")
```

---

## Phase 4: Error Memory (Learning from Failures)

### `memory/error_store.py`
```python
import json, hashlib, chromadb
from datetime import datetime
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

ERROR_COLLECTION = "upgrade_errors"

def get_error_collection():
    client = chromadb.PersistentClient(path="./chroma_db")
    emb_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    return client.get_or_create_collection(
        name=ERROR_COLLECTION,
        embedding_function=emb_fn,
    )

def store_error(
    library: str,
    from_version: str,
    to_version: str,
    error_message: str,
    context_code: str,
    fix_applied: str = None,
    fix_worked: bool = False,
):
    """
    Stores a failed upgrade attempt as a searchable document.
    When fix_worked=True, the fix becomes high-signal knowledge.
    """
    doc_text = f"""
    UPGRADE ERROR — {library} {from_version} → {to_version}
    
    ERROR:
    {error_message}
    
    CODE CONTEXT:
    {context_code}
    
    FIX APPLIED:
    {fix_applied or 'None yet'}
    
    FIX STATUS: {'VERIFIED WORKING' if fix_worked else 'UNVERIFIED'}
    """

    uid = hashlib.md5(f"{library}{from_version}{to_version}{error_message}".encode()).hexdigest()

    get_error_collection().upsert(
        ids=[uid],
        documents=[doc_text],
        metadatas=[{
            "library": library,
            "from_version": from_version,
            "to_version": to_version,
            "fix_worked": str(fix_worked),
            "recorded_at": datetime.utcnow().isoformat(),
            "type": "error_memory",
        }],
    )
    print(f"[ErrorStore] Stored {'verified fix' if fix_worked else 'error'} for {library}")

def confirm_fix(error_id: str, fix_text: str):
    """Call this after a fix is confirmed working to upgrade its signal."""
    col = get_error_collection()
    existing = col.get(ids=[error_id])
    if existing["documents"]:
        updated = existing["documents"][0].replace(
            "FIX STATUS: UNVERIFIED", "FIX STATUS: VERIFIED WORKING"
        ).replace("FIX APPLIED:\n    None yet", f"FIX APPLIED:\n    {fix_text}")
        col.upsert(
            ids=[error_id],
            documents=[updated],
            metadatas=[{**existing["metadatas"][0], "fix_worked": "True"}]
        )
```

---

## Phase 5: Hybrid Retriever

### `retrieval/retriever.py`
```python
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

def get_collection(name: str):
    client = chromadb.PersistentClient(path="./chroma_db")
    emb_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    return client.get_or_create_collection(name=name, embedding_function=emb_fn)

def retrieve(query: str, library: str = None, n_results: int = 6) -> list[dict]:
    """
    Retrieves from both knowledge base AND error memory, 
    prioritizing verified fixes.
    """
    where = {"source": {"$contains": library}} if library else None

    # Search general upgrade knowledge
    kb = get_collection("upgrade_knowledge")
    kb_results = kb.query(
        query_texts=[query],
        n_results=n_results,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    # Search past errors/fixes
    em = get_collection("upgrade_errors")
    em_results = em.query(
        query_texts=[query],
        n_results=4,
        include=["documents", "metadatas", "distances"],
    )

    # Merge and rank — verified fixes get a score boost
    chunks = []
    for doc, meta, dist in zip(
        kb_results["documents"][0],
        kb_results["metadatas"][0],
        kb_results["distances"][0],
    ):
        chunks.append({"text": doc, "meta": meta, "score": 1 - dist, "source": "kb"})

    for doc, meta, dist in zip(
        em_results["documents"][0],
        em_results["metadatas"][0],
        em_results["distances"][0],
    ):
        boost = 0.2 if meta.get("fix_worked") == "True" else 0.0
        chunks.append({"text": doc, "meta": meta, "score": (1 - dist) + boost, "source": "error_memory"})

    return sorted(chunks, key=lambda x: x["score"], reverse=True)[:n_results]
```

---

## Phase 6: Upgrade Agent

### `agent/upgrade_agent.py`
```python
from langchain_community.llms import Ollama  # or swap for ChatAnthropic
from langchain.prompts import PromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from retrieval.retriever import retrieve
from memory.error_store import store_error

PROMPT = PromptTemplate.from_template("""
You are an expert software engineer specializing in library upgrades.

## Upgrade Context
Library: {library}
From version: {from_version}  →  To version: {to_version}

## Retrieved Knowledge (docs + past errors/fixes)
{context}

## Task
{task}

Respond with:
1. Step-by-step upgrade instructions
2. Known breaking changes to address
3. Code changes needed (show before/after)
4. Risks and warnings
""")

def build_context(chunks: list[dict]) -> str:
    parts = []
    for c in chunks:
        tag = "[VERIFIED FIX]" if c["source"] == "error_memory" and c["meta"].get("fix_worked") == "True" else ""
        parts.append(f"{tag}\n{c['text']}\n---")
    return "\n".join(parts)

def run_upgrade(library: str, from_version: str, to_version: str, task: str):
    query = f"{library} upgrade {from_version} to {to_version} {task}"
    chunks = retrieve(query, library=library)
    context = build_context(chunks)

    llm = Ollama(model="llama3")  # swap: ChatAnthropic(model="claude-sonnet-4-20250514")
    chain = PROMPT | llm

    result = chain.invoke({
        "library": library,
        "from_version": from_version,
        "to_version": to_version,
        "context": context,
        "task": task,
    })
    return result

def report_error(library, from_v, to_v, error_msg, context_code):
    """Call this when an upgrade attempt fails in CI/CD."""
    store_error(
        library=library,
        from_version=from_v,
        to_version=to_v,
        error_message=error_msg,
        context_code=context_code,
        fix_applied=None,
        fix_worked=False,
    )
```

---

## Phase 7: Scheduled Re-Crawl

### `scheduler/refresh.py`
```python
import schedule, time, asyncio
from ingestion.crawler import crawl_all
from ingestion.embedder import ingest_documents

def refresh_knowledge():
    print("Re-crawling knowledge sources...")
    docs = asyncio.run(crawl_all())
    ingest_documents(docs)
    print(f"Knowledge refresh complete. {len(docs)} sources updated.")

# Run daily
schedule.every().day.at("02:00").do(refresh_knowledge)

if __name__ == "__main__":
    refresh_knowledge()  # Run immediately on start
    while True:
        schedule.run_pending()
        time.sleep(3600)
```

---

## Phase 8: CI/CD Feedback Hook

Add this to your upgrade pipeline (GitHub Actions, etc.):

```python
# In your upgrade CI script
from agent.upgrade_agent import report_error
from memory.error_store import store_error

try:
    # ... run the actual upgrade (bundle update, etc.)
    subprocess.check_output(["bundle", "update", "rails"], stderr=subprocess.STDOUT)
except subprocess.CalledProcessError as e:
    report_error(
        library="rails",
        from_v="7.0",
        to_v="7.1",
        error_msg=e.output.decode(),
        context_code=open("Gemfile.lock").read(),
    )
    raise
```

---

## Installation

```bash
pip install crawl4ai langchain langchain-community chromadb \
            sentence-transformers schedule ollama
# Pull a local LLM
ollama pull llama3
```

---

## Roadmap

- [ ] **Phase 1**: Crawler + ChromaDB ingestion
- [ ] **Phase 2**: Basic RAG retrieval + LLM response
- [ ] **Phase 3**: Error memory store wired to CI
- [ ] **Phase 4**: Verified-fix scoring boost in retriever
- [ ] **Phase 5**: Scheduled re-crawl
- [ ] **Phase 6**: Web UI (Streamlit/Gradio) for interactive upgrades
- [ ] **Phase 7**: Auto-PR generation with patches
