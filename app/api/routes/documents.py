"""Knowledge-base document upload, text ingestion, listing, and deletion routes."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from pydantic import BaseModel, Field

from app.rag.service import RAGService
from app.security.guardrails import require_api_key

router = APIRouter(
    prefix="/api/v1/documents",
    tags=["Documents & RAG"],
    dependencies=[Depends(require_api_key)],
)


class IngestTextRequest(BaseModel):
    """Ingest raw text or markdown content directly into the RAG knowledge base."""

    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=1, max_length=200000)


def _get_rag(request: Request) -> RAGService:
    rag = getattr(request.app.state, "rag_service", None)
    if rag is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG service is not initialized.",
        )
    return rag


@router.get("", summary="List indexed documents and vector store stats")
async def list_documents(
    rag_service: Annotated[RAGService, Depends(_get_rag)],
) -> dict[str, Any]:
    return {
        "stats": rag_service.stats(),
        "documents": rag_service.list_documents(),
    }


@router.post("/upload", summary="Upload and index one or more documents")
async def upload_documents(
    files: Annotated[list[UploadFile], File()],
    rag_service: Annotated[RAGService, Depends(_get_rag)],
) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    results: list[dict[str, Any]] = []
    for f in files:
        filename = f.filename or "document.txt"
        data = await f.read()
        try:
            res = await rag_service.ingest_bytes(filename, data)
            results.append(res)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"uploaded": results, "stats": rag_service.stats()}


@router.post("/ingest-text", summary="Ingest raw text or markdown notes")
async def ingest_text(
    body: IngestTextRequest,
    rag_service: Annotated[RAGService, Depends(_get_rag)],
) -> dict[str, Any]:
    try:
        res = await rag_service.ingest_text(body.title, body.content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"document": res, "stats": rag_service.stats()}


@router.post("/reindex", summary="Incrementally ingest documents from knowledge directory")
async def reindex_knowledge_dir(
    rag_service: Annotated[RAGService, Depends(_get_rag)],
    force: bool = False,
) -> dict[str, Any]:
    summary = await rag_service.ingest_directory(force=force)
    return {"summary": summary, "stats": rag_service.stats()}


@router.delete("/{doc_id}", summary="Remove a document and its chunks from the vector store")
async def delete_document(
    doc_id: str,
    rag_service: Annotated[RAGService, Depends(_get_rag)],
) -> dict[str, Any]:
    removed = rag_service.delete_document(doc_id)
    if removed == 0:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return {"doc_id": doc_id, "removed_chunks": removed, "stats": rag_service.stats()}
