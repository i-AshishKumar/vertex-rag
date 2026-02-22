import os
import glob
import hashlib
from typing import List

from dotenv import load_dotenv
from tqdm import tqdm

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from langchain_google_vertexai import VectorSearchVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings


def load_pdfs(pdf_dir: str) -> List[Document]:
    pdf_paths = sorted(glob.glob(os.path.join(pdf_dir, "**/*.pdf"), recursive=True))
    all_docs: List[Document] = []

    for path in tqdm(pdf_paths, desc="Loading PDFs"):
        loader = PyPDFLoader(path)
        docs = loader.load()
        for d in docs:
            d.metadata = d.metadata or {}
            d.metadata["source_file"] = os.path.basename(path)
            d.metadata["source_path"] = os.path.abspath(path)
        all_docs.extend(docs)

    return all_docs


def chunk_docs(docs: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        length_function=len,
        is_separator_regex=False,
    )
    return splitter.split_documents(docs)


def stable_id(text: str, meta: dict) -> str:
    """
    Vertex deployed index IDs allow letters/numbers/underscores. We'll keep ids short-ish.
    This makes re-runs idempotent (same chunk -> same id).
    """
    base = f"{meta.get('source_file','unknown')}|{meta.get('page','?')}|{text}"
    h = hashlib.sha1(base.encode("utf-8")).hexdigest()[:24]
    return f"doc_{h}"


def main():
    load_dotenv()

    project_id = os.environ["PROJECT_ID"]
    region = os.environ["REGION"]
    bucket_name = os.environ["GCS_BUCKET"]

    index_id = os.environ["VECTOR_INDEX_ID"]
    endpoint_id = os.environ["VECTOR_INDEX_ENDPOINT_ID"]

    embedding_model_name = os.getenv("EMBEDDING_MODEL", "text-embedding-005")
    pdf_dir = os.getenv("PDF_DIR", "./pdfs")

    if not os.path.isdir(pdf_dir):
        raise ValueError(f"PDF_DIR does not exist: {pdf_dir}")

    # Embeddings (Vertex backend)
    embeddings = GoogleGenerativeAIEmbeddings(
        model=embedding_model_name,
        vertexai=True,
        project=project_id,
        location=region,
        # helps avoid "hangs" that are actually long waits
        request_options={"timeout": 120},
        # improves retrieval quality for RAG-style doc embeddings
        task_type="RETRIEVAL_DOCUMENT",
    )

    vector_store = VectorSearchVectorStore.from_components(
        project_id=project_id,
        region=region,
        gcs_bucket_name=bucket_name,
        index_id=index_id,
        endpoint_id=endpoint_id,
        embedding=embeddings,
        stream_update=True,
    )

    print(f"Loading PDFs from: {pdf_dir}")
    raw_docs = load_pdfs(pdf_dir)

    print(f"Loaded {len(raw_docs)} page docs. Chunking...")
    chunks = chunk_docs(raw_docs)
    print(f"Created {len(chunks)} chunks.")

    texts = [c.page_content for c in chunks]
    metadatas = [c.metadata for c in chunks]
    ids = [stable_id(c.page_content, c.metadata) for c in chunks]

    # Tune these
    EMBED_BATCH = int(os.getenv("EMBED_BATCH", "64"))       # <= 100 is required by API :contentReference[oaicite:1]{index=1}
    UPSERT_BATCH = int(os.getenv("UPSERT_BATCH", "100"))    # upsert smaller batches for stability

    print("Embedding + upserting in batches...")

    for start in tqdm(range(0, len(texts), UPSERT_BATCH), desc="Upserting batches"):
        end = min(start + UPSERT_BATCH, len(texts))

        batch_texts = texts[start:end]
        batch_metas = metadatas[start:end]
        batch_ids = ids[start:end]

        # 1) Embed in smaller batches (internal batching exists, but we control it explicitly)
        batch_embs = embeddings.embed_documents(batch_texts, batch_size=EMBED_BATCH)

        # 2) Upsert with precomputed embeddings (avoids re-embedding inside vectorstore)
        vector_store.add_texts_with_embeddings(
            texts=batch_texts,
            embeddings=batch_embs,
            metadatas=batch_metas,
            ids=batch_ids,
        )

    print(f"✅ Done. Upserted {len(texts)} chunks.")


if __name__ == "__main__":
    main()