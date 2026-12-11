import hashlib
import os
import tempfile
import uuid

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

st.set_page_config(page_title="PDF RAG", page_icon="📄", layout="wide")
st.title("Ask your PDFs")
st.caption("Upload one or more PDFs, index them, then ask questions grounded in their content.")

if not os.getenv("OPENAI_API_KEY"):
    st.error("Add OPENAI_API_KEY to your .env file, then restart the app.")
    st.stop()

from data_loader import embed_texts, load_and_chunk_pdf
from vector_db import QdrantStorage


try:
    qdrant = QdrantStorage()
    qdrant_error = None
except Exception as exc:
    qdrant = None
    qdrant_error = str(exc)

with st.sidebar:
    st.header("Documents")
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )
    index_clicked = st.button(
        "Index PDFs",
        type="primary",
        disabled=not uploaded_files,
        use_container_width=True,
    )
    st.divider()
    top_k = st.slider("Retrieved chunks (top_k)", min_value=1, max_value=20, value=5)
    st.caption("Qdrant must be running at http://localhost:6333.")


def index_pdf(file_name: str, pdf_bytes: bytes, store: QdrantStorage) -> tuple[str, int]:
    source_id = hashlib.sha256(pdf_bytes).hexdigest()
    suffix = os.path.splitext(file_name)[1] or ".pdf"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
            temp_file.write(pdf_bytes)
            temp_path = temp_file.name

        chunks = load_and_chunk_pdf(temp_path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

    if not chunks:
        raise ValueError("No readable text was found in this PDF.")

    vectors = embed_texts(chunks)
    ids = [
        str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{index}"))
        for index in range(len(chunks))
    ]
    payloads = [
        {"source": source_id, "filename": file_name, "text": chunk}
        for chunk in chunks
    ]
    store.upsert(ids, vectors, payloads)
    return source_id, len(chunks)


if index_clicked:
    if qdrant is None:
        st.error(f"Cannot connect to Qdrant at http://localhost:6333: {qdrant_error}")
    for pdf in uploaded_files:
        if qdrant is None:
            break
        pdf_bytes = pdf.getvalue()
        try:
            with st.spinner(f"Reading, chunking, and indexing {pdf.name}…"):
                _, chunk_count = index_pdf(pdf.name, pdf_bytes, qdrant)
            st.success(f"Indexed {pdf.name}: {chunk_count} chunks.")
        except Exception as exc:
            st.error(f"Could not index {pdf.name}: {exc}")


indexed_files = []
if qdrant is not None:
    try:
        indexed_files = qdrant.list_sources()
    except Exception as exc:
        st.error(f"Could not load the indexed file list from Qdrant: {exc}")

if qdrant_error:
    st.warning("Start the Qdrant Docker container to browse, index, or search stored PDFs.")

if indexed_files:
    st.subheader("Files indexed in Qdrant")
    st.dataframe(
        [{"File": item["filename"], "Chunks": item["chunks"]} for item in indexed_files],
        hide_index=True,
        use_container_width=True,
    )

    with st.expander("Manage indexed PDFs"):
        file_details = {item["source_id"]: item for item in indexed_files}
        with st.form("delete_indexed_pdfs"):
            selected_sources = st.multiselect(
                "Select PDFs to remove",
                options=list(file_details),
                format_func=lambda source_id: (
                    f"{file_details[source_id]['filename']} "
                    f"({file_details[source_id]['chunks']} chunks)"
                ),
            )
            confirm_delete = st.checkbox(
                "I understand this permanently deletes the selected data from Qdrant."
            )
            delete_submitted = st.form_submit_button("Delete selected PDFs")

        if delete_submitted:
            if not selected_sources:
                st.warning("Select at least one PDF to delete.")
            elif not confirm_delete:
                st.warning("Confirm the deletion by checking the box above.")
            elif qdrant is None:
                st.error("Cannot connect to Qdrant, so no data was deleted.")
            else:
                try:
                    qdrant.delete_sources(selected_sources)
                    st.success(f"Deleted {len(selected_sources)} PDF(s) from Qdrant.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not delete the selected PDFs: {exc}")
else:
    st.info("No PDFs are indexed in this Qdrant collection yet.")

question = st.text_area(
    "Your question",
    placeholder="What would you like to know from the uploaded PDFs?",
    disabled=not indexed_files or qdrant is None,
)
ask_clicked = st.button("Ask", disabled=not indexed_files or qdrant is None or not question.strip())


if ask_clicked:
    try:
        with st.spinner("Searching the PDFs and drafting an answer…"):
            query_vector = embed_texts([question.strip()])[0]
            result = qdrant.search(query_vector, top_k=top_k)

            if not result["contexts"]:
                st.warning("No matching text was found in the indexed PDFs.")
            else:
                context_text = "\n\n".join(
                    f"[{index + 1}] {text}"
                    for index, text in enumerate(result["contexts"])
                )
                response = OpenAI().chat.completions.create(
                    model="gpt-4o-mini",
                    temperature=0.1,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Answer using only the provided PDF context. "
                                "If it does not contain the answer, say no answer was found. "
                                "Do not make up an answer."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Context:\n{context_text}\n\n"
                                f"Question: {question.strip()}"
                            ),
                        },
                    ],
                )
                answer = response.choices[0].message.content or "No answer was returned."
                st.subheader("Answer")
                st.markdown(answer)

                filenames = {
                    item["source_id"]: item["filename"] for item in indexed_files
                }
                source_names = [filenames.get(source_id, source_id) for source_id in result["sources"]]
                if source_names:
                    st.caption("Retrieved from: " + ", ".join(dict.fromkeys(source_names)))

                with st.expander("Retrieved text"):
                    for index, text in enumerate(result["contexts"], start=1):
                        st.markdown(f"**Chunk {index}**")
                        st.write(text)
    except Exception as exc:
        st.error(f"The question could not be answered: {exc}")
