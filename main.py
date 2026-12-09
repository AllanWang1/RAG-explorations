import logging
from fastapi import FastAPI
import inngest
import inggest.fast_api
from inngest.experimental import ai
from dotenv import load_dotenv
import uuid
import os
import datetime

load_dotenv()

inngest_client = inngest.Inngest(
    app_id="rag_app",
    logging=logging.getLogger("uvicorn"),
    is_production=False, # In production, this requires more security to call inngest functions
    serializer=inngest.PydanticSerializer()
)


# Set up normal API via FastAPI
app = FastAPI()

inngest.fast_api.serve(app, inngest_client, [])