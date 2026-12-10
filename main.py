import logging
from fastapi import FastAPI
import inngest
import inngest.fast_api
from inngest.experimental import ai
from dotenv import load_dotenv
import uuid
import os
import datetime
from data_loader import load_and_chunk_pdf, embed_texts
from vector_db import QdrantStorage
from rag_types import SearchResult, UpsertResult, ChunkAndSrc, QueryResult

load_dotenv()

inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False, # In production, this requires more security to call inngest functions
    serializer=inngest.PydanticSerializer()
)

# Decorator
@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf")
)
async def rag_ingest_pdf(context: inngest.Context): 
    def _load() -> ChunkAndSrc: 
        pdf_path = context.event.data["pdf_path"]
        source_id = context.event.data.get("source_id", pdf_path)
        chunks = load_and_chunk_pdf(pdf_path)
        return ChunkAndSrc(chunks=chunks, source_id=source_id)
    
    def _upsert(chunks_and_src: ChunkAndSrc) -> UpsertResult: 
        chunks = chunks_and_src.chunks
        source_id = chunks_and_src.source_id
        vecs = embed_texts(chunks)
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
        payloads = [{"source": source_id, "text": chunks[i]} for i in range(len(chunks))]
        QdrantStorage().upsert(ids, vecs, payloads)
        return UpsertResult(upserted=len(chunks))
    
    chunks_and_src = await context.step.run("load-and-chunk", lambda: _load(), output_type=ChunkAndSrc)
    ingested = await context.step.run("embed-and-upsert", lambda: _upsert(chunks_and_src), output_type=UpsertResult)
    return ingested.model_dump()

@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf")
)
async def rag_query_pdf(context: inngest.Context): 
    def _search(question: str, top_k: int = 5): 
        query_vec = embed_texts([question])[0]
        store = QdrantStorage()
        found = store.search(query_vec, top_k)
        return SearchResult(contexts=found["contexts"], sources=found["sources"])
    
    question = context.event.data["question"]
    top_k = int(context.event.data.get("top_k", 5))
    
    found = await context.step.run("embed-and-search", lambda: _search(question, top_k), output_type=SearchResult)
    
    context_str = "\n\n".join(f"- {c}" for c in found.contexts)
    user_content = (
        "Use the context below to answer the question. \n\n"
        f"Context:\n{context_str}\n\n"
        f"Question: {question}\n\n"
        "Answer the question using the context. If the context does not contain the answer, ensure no answer found is returned. Do not make up an answer."
    )
    
    adapter = ai.openai.Adapter(
        auth_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-4o-mini",
    )
    
    res = await context.step.ai.infer(
        "llm-answer", 
        adapter=adapter,
        body={
            "max_tokens": 1024,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": "You answer questions using only the provided context."},
                {"role": "user", "content": user_content}
            ]
        }
    )
    
    answer = res["choices"][0]["message"]["content"].strip()
    return {"answer": answer, "sources": found.sources, "num_contexts": len(found.contexts)}

# Set up normal API via FastAPI, requests are sent to Inngest for processing and then sent to our own
app = FastAPI()

inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf])
