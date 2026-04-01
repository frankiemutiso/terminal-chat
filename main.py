import os
from pathlib import Path
from typing import Generator
import uuid
from dotenv import load_dotenv

import psycopg2
from psycopg2.extras import execute_values
from pgvector.psycopg2 import register_vector

from pypdf import PdfReader
from openai import OpenAI

load_dotenv()

DB_CONFIG = {
    "host": os.getenv("POSTGRES_HOST", "localhost"),
    "port": os.getenv("POSTGRES_PORT", 5432),
    "dbname": os.getenv("POSTGRES_DB", "dbname"),
    "user": os.getenv("POSTGRES_USER", "user"),
    "password": os.getenv("POSTGRES_PASSWORD", "password")
}

EMBEDDING_MODEL = "text-embedding-3-small"
VECTOR_DIMENSION = 1536
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 10

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def get_conn():
    conn = psycopg2.connect(**DB_CONFIG)
    register_vector(conn)
    return conn

def setup_db():    
    ddl = f"""
    CREATE TABLE IF NOT EXISTS documents (
        id          UUID PRIMARY KEY,
        pdf_name    TEXT NOT NULL,
        page        INTEGER NOT NULL,
        chunk_index INTEGER NOT NULL,
        chunk_text  TEXT NOT NULL,
        embedding   VECTOR({VECTOR_DIMENSION}) NOT NULL,
        created_at  TIMESTAMPTZ DEFAULT NOW()
        );

    CREATE INDEX IF NOT EXISTS documents_embedding_idx 
        ON documents 
        USING ivfflat (embedding vector_cosine_ops) 
        WITH (lists = 100);
    """

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(ddl)
        conn.commit()
    print("Database setup completed.")

def extract_pages(pdf_path:str) -> list[tuple[int, str]]:
    print("Extracting pages...")
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            pages.append((i, text))
    return pages

def chunk_text(text:str, chunk_size:int=CHUNK_SIZE, overlap:int=CHUNK_OVERLAP) -> Generator[str, None, None]:
    if not text or not text.strip():
        return

    text_len = len(text)
    start = 0

    while start < text_len:
        end = min(start + chunk_size, text_len)
        boundary = text.rfind(' ', start, end)

        if boundary != -1 and boundary > start + chunk_size // 2:
            end = boundary

        chunk = text[start:end].strip()
        if chunk:
            yield chunk

        if end >= text_len:
            break

        next_start = end - overlap
        if next_start <= start:
            # Prevent infinite loops on non-progressing boundaries
            next_start = end
        start = max(0, next_start)


def embed(texts:list[str]) -> list[list[float]]:
    print("Embedding...")
    response = openai_client.embeddings.create(input=texts, model=EMBEDDING_MODEL)
    return [e.embedding for e in response.data]

def ingest_pdf(pdf_path:str, batch_size:int=64) -> int:
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    pdf_name = path.name
    print(f"Processing PDF: {pdf_name}")

    pages = extract_pages(pdf_path)
    print(f"Extracted {len(pages)} pages from PDF.")

    total_chunks = 0
    with get_conn() as conn:
        with conn.cursor() as cur:
            batch_texts = []
            batch_rows = []

            def flush_batch():
                nonlocal total_chunks, batch_texts, batch_rows
                if not batch_texts:
                    return

                embeddings = embed(batch_texts)
                rows = []
                for (page, cidx, text), vec in zip(batch_rows, embeddings):
                    rows.append((str(uuid.uuid7()), pdf_name, page, cidx, text, vec))

                execute_values(
                    cur,
                    """
                    INSERT INTO documents (id, pdf_name, page, chunk_index, chunk_text, embedding)
                    VALUES %s
                    """,
                    rows,
                    template="(%s, %s, %s, %s, %s, %s::vector)"
                )

                total_chunks += len(rows)
                batch_texts = []
                batch_rows = []

            for page_num, page_text in pages:
                print("Processing page:", page_num)
                for idx, chunk in enumerate(chunk_text(page_text)):
                    batch_texts.append(chunk)
                    batch_rows.append((page_num, idx, chunk))

                    if len(batch_texts) >= batch_size:
                        flush_batch()

            flush_batch()
            conn.commit()

    return total_chunks

def ingest_directory(dir_path:str, pattern:str="**/*.pdf") -> int:
    total = 0
    for pdf_path in Path(dir_path).glob(pattern):
        try:
            count = ingest_pdf(str(pdf_path))
            print(f"Ingested {count} chunks from {pdf_path.name}")
            total += count
        except Exception as e:
            print(f"Error processing {pdf_path.name}: {e}")
    print(f"Total chunks ingested: {total}")
    return total

def search(
        query:str,
        top_k:int=TOP_K,
        pdf_filter: str|None=None,
        similarity_threshold: float = 0.0
) -> list[dict]:
    [query_vec] = embed([query])
    sql = """
        SELECT 
            id, 
            pdf_name, 
            page, 
            chunk_index, 
            chunk_text, 
            1 - (embedding <=> %s::vector) AS similarity
        FROM documents
        {where}
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """
    params:list = [query_vec, query_vec, top_k]

    if pdf_filter:
        sql = sql.format(where="WHERE pdf_name = %s")
        params = [query_vec, pdf_filter, query_vec, top_k]
    else:
        sql = sql.format(where="")
    
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()    
    
    results = [
        {
            "id": str(row[0]),
            "pdf_name": row[1],
            "page": row[2],
            "chunk_index": row[3],
            "chunk_text": row[4],
            "similarity": round(float(row[5]), 4)
        }
        for row in rows
    ]

    print(f'\n🔍 Query: "{query}"')
    print(f"   {len(results)} results\n")
    for i, r in enumerate(results, 1):
        print(f"  [{i}] score={r['similarity']}  {r['pdf_name']} p.{r['page']}")
        print(f"      {r['chunk_text']}")
        print()
    
    # Filter results by similarity threshold
    if similarity_threshold > 0.0:
        results = [r for r in results if r["similarity"] >= similarity_threshold]
    
    return results

def augment_results_for_llm(
        query: str,
        results: list[dict],
        system_prompt: str | None = None
) -> dict:
    # Format context from search results
    context_parts = []
    sources_set = set()
    
    for i, result in enumerate(results, 1):
        context_parts.append(
            f"[Source {i}] {result['pdf_name']} (Page {result['page']}, "
            f"Confidence: {result['similarity']:.1%})\n"
            f"{result['chunk_text']}\n"
        )
        sources_set.add(f"{result['pdf_name']} (p. {result['page']})")
    
    context = "\n".join(context_parts)
    
    # Default system prompt if none provided
    if system_prompt is None:
        system_prompt = (
            "You are a helpful RAG (Retrieval-Augmented Generation) assistant. "
            "Use the provided context to answer questions accurately and cite your sources. "
            "If the context doesn't contain relevant information, say so clearly. "
            "Always maintain a professional and helpful tone."
        )
    
    # Create user message that incorporates the query
    user_message = (
        f"Context from documents:\n\n{context}\n\n"
        f"Question: {query}"
    )
    
    return {
        "system": system_prompt,
        "context": context,
        "user_message": user_message,
        "sources": sorted(list(sources_set)),
        "result_count": len(results)
    }

def rag_query(
        query: str,
        custom_system_prompt: str | None = None,
        top_k: int = TOP_K,
        pdf_filter: str | None = None
) -> dict:
    results = search(query, top_k=top_k, pdf_filter=pdf_filter, similarity_threshold=0.3)
    
    if not results:
        return {
            "system": "You are a helpful assistant.",
            "context": "No relevant documents found.",
            "user_message": f"Question: {query}",
            "sources": [],
            "result_count": 0
        }
    
    return augment_results_for_llm(query, results, system_prompt=custom_system_prompt)

def query_llm_with_rag(query: str, **kwargs) -> str:
    rag_input = rag_query(query, **kwargs)
    
    # Combine context with system prompt
    system_prompt = rag_input["system"] + "\n\n" + rag_input["context"]
    user_message = f"Question: {query}"
    
    response = openai_client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ],
        max_tokens=1024,
        temperature=0.2
    )
    
    return response.choices[0].message.content.strip()

def get_input():
    print("Enter your question (or 'exit' to quit):")
    while True:
        user_input = input("> ")
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        answer = query_llm_with_rag(user_input)
        print(f"Answer: {answer}\n")

if __name__ == "__main__":
    # 1. Initialise the database (run once)
    # setup_db()
 
    # 2. Ingest PDFs
    # ingest_directory("./pdfs")
 
    # 3. Search
    get_input()
