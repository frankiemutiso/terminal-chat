# Terminal Chat (RAG PDF Search)

A lightweight end-to-end retrieval-augmented generation (RAG) Python app that:
- ingests PDF documents into PostgreSQL using pgvector
- stores document chunks and OpenAI embeddings
- performs semantic search with vector similarity
- assembles retrieved context into LLM prompts
- returns answers via OpenAI Chat Completion

## Features

- `setup_db()`: create `documents` table + vector index
- `ingest_pdf()` / `ingest_directory()`: parse PDFs, chunk text, compute embeddings, save to DB
- `search(query, top_k, pdf_filter, similarity_threshold)`: vector search + optional threshold
- `augment_results_for_llm()`: format search results + context for LLM
- `rag_query()`: complete retrieval + augmentation pipeline
- `query_llm_with_rag()`: send to OpenAI chat model and get response

## Requirements

- Python 3.10+
- PostgreSQL with `pgvector` extension installed
- OpenAI API key

## Setup

1. Create a `.env` with your secrets:
   ```ini
   OPENAI_API_KEY=your_api_key
   POSTGRES_HOST=localhost
   POSTGRES_PORT=5432
   POSTGRES_DB=dbname
   POSTGRES_USER=user
   POSTGRES_PASSWORD=password
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run initial DB setup:
   ```python
   python main.py
   ```
   Uncomment `setup_db()` in `if __name__ == '__main__'` or call it interactively.

## Usage

### Ingest PDF(s)
```python
from main import setup_db, ingest_pdf, ingest_directory

setup_db()
ingest_pdf('pdfs/your-file.pdf')
ingest_directory('pdfs')
```

### Search + RAG
```python
from main import query_llm_with_rag

answer = query_llm_with_rag('What is oak special fund?', top_k=5, similarity_threshold=0.65)
print(answer)
```

### Raw search
```python
from main import search

results = search('machine learning architecture', top_k=5, similarity_threshold=0.7)
for r in results:
    print(r['similarity'], r['chunk_text'][:200])
```

## Notes

- `similarity` in results is `1 - cosine_distance`, closer to 1 = more related.
- `pdf_filter` selects only a specific PDF by name.
- Keep `CHUNK_SIZE` and `CHUNK_OVERLAP` tuned for your docs.
