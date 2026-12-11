import io
import math
from typing import Any

from google import genai
from google.genai import types
from pypdf import PdfReader
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import Document, DocumentChunk

client = genai.Client(api_key=settings.gemini_api_key)


def extract_text(file_bytes: bytes, filename: str) -> str:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages).strip()
    return file_bytes.decode("utf-8", errors="ignore").strip()


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(cleaned), step):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(cleaned):
            break
    return chunks


def _normalize_vector(vec: list[float]) -> list[float]:
    # Gemini Embedding MRL dimensions below 3072 benefit from L2 normalization
    if len(vec) == 3072:
        return vec
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return vec
    return [x / norm for x in vec]


async def embed_texts(texts: list[str], task_type: str) -> list[list[float]]:
    if not texts:
        return []
    vectors: list[list[float]] = []
    # Process in small batches for predictable latency and error handling
    batch_size = 16
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = await client.aio.models.embed_content(
            model=settings.embedding_model,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=settings.embedding_dimensions,
            ),
        )
        for item in response.embeddings:
            vectors.append(_normalize_vector(list(item.values)))
    return vectors


async def ingest_document(
    db: AsyncSession, filename: str, content_type: str, file_bytes: bytes
) -> Document:
    raw_text = extract_text(file_bytes, filename)
    if not raw_text:
        raise ValueError("Uploaded file contains no extractable text.")

    chunks = chunk_text(raw_text)
    embeddings = await embed_texts(chunks, task_type="RETRIEVAL_DOCUMENT")

    doc = Document(
        filename=filename,
        content_type=content_type or "application/octet-stream",
        chunk_count=len(chunks),
    )
    db.add(doc)
    await db.flush()

    db_chunks = [
        DocumentChunk(
            document_id=doc.id,
            chunk_index=idx,
            content=chunk_content,
            embedding=emb,
        )
        for idx, (chunk_content, emb) in enumerate(zip(chunks, embeddings))
    ]
    db.add_all(db_chunks)
    await db.commit()
    await db.refresh(doc)
    return doc


async def query_rag(
    db: AsyncSession, question: str, top_k: int = 4
) -> dict[str, Any]:
    query_vecs = await embed_texts([question], task_type="RETRIEVAL_QUERY")
    query_vec = query_vecs[0]

    distance_col = DocumentChunk.embedding.cosine_distance(query_vec)
    stmt = (
        select(
            DocumentChunk.id,
            DocumentChunk.chunk_index,
            DocumentChunk.content,
            Document.filename,
            distance_col.label("distance"),
        )
        .join(Document, DocumentChunk.document_id == Document.id)
        .order_by(distance_col.asc())
        .limit(top_k)
    )
    rows = (await db.execute(stmt)).all()

    if not rows:
        return {
            "answer": "No documents have been indexed yet. Upload a PDF, Markdown, or text document via POST /ingest first.",
            "sources": [],
        }

    context_blocks: list[str] = []
    sources: list[dict[str, Any]] = []

    for idx, row in enumerate(rows, start=1):
        similarity = round(max(0.0, 1.0 - float(row.distance)), 4)
        context_blocks.append(f"[Source {idx} | {row.filename} #chunk-{row.chunk_index}]\n{row.content}")
        sources.append(
            {
                "source_id": idx,
                "filename": row.filename,
                "chunk_index": row.chunk_index,
                "similarity": similarity,
                "excerpt": row.content[:220] + ("..." if len(row.content) > 220 else ""),
            }
        )

    context_text = "\n\n---\n\n".join(context_blocks)
    system_instruction = (
        "You are a precise technical assistant. Answer the user's question using ONLY the provided "
        "context excerpts. Cite sources inline as [Source 1], [Source 2], etc. If the answer is not "
        "contained in the provided context, state clearly that the context does not contain that information."
    )
    prompt = f"Context:\n{context_text}\n\nQuestion:\n{question}"

    response = await client.aio.models.generate_content(
        model=settings.chat_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
        ),
    )

    return {
        "answer": response.text or "",
        "sources": sources,
    }
