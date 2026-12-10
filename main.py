import logging
from fastapi import FastAPI
import inngest
import inngest.fast_api
from inngest.experimental import ai
from dotenv import load_dotenv
import uuid
import os
import datetime
from data_loader import load_and_check_pdf, embed_texts
from vector_db import QdrantStorage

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
    return {"hello": "world"}

# Set up normal API via FastAPI, requests are sent to Inngest for processing and then sent to our own
app = FastAPI()

inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf])
