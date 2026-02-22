import os
import time
from dotenv import load_dotenv

from langchain_google_vertexai import VectorSearchVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

from langchain_core.prompts import ChatPromptTemplate


def format_docs(docs):
    lines = []
    for d in docs:
        src = d.metadata.get("source_file", "unknown")
        # PyPDFLoader page is usually 0-based; show 1-based to humans
        page0 = d.metadata.get("page", None)
        page = (page0 + 1) if isinstance(page0, int) else "?"
        lines.append(f"[{src} p.{page}] {d.page_content}")
    return "\n\n".join(lines)


def main():
    load_dotenv()

    project_id = os.environ["PROJECT_ID"]
    region = os.environ["REGION"]
    bucket_name = os.environ["GCS_BUCKET"]
    index_id = os.environ["VECTOR_INDEX_ID"]
    endpoint_id = os.environ["VECTOR_INDEX_ENDPOINT_ID"]

    embedding_model_name = os.getenv("EMBEDDING_MODEL", "text-embedding-005")
    # Use an actually available model in your project, e.g. gemini-1.5-pro / gemini-1.5-flash
    llm_model_name = os.getenv("LLM_MODEL", "gemini-1.5-pro")

    # Embeddings + vector store
    embeddings = GoogleGenerativeAIEmbeddings(
        model=embedding_model_name,
        vertexai=True,
        project=project_id,
        location=region,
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

    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    # LLM with streaming enabled (required for TTFT)
    llm = ChatGoogleGenerativeAI(
        model=llm_model_name,
        vertexai=True,
        project=project_id,
        location=region,
        temperature=0.2,
        streaming=True,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful assistant. Answer using ONLY the provided context. "
                "If the answer isn't in the context, say you don't know. "
                "When possible, include source hints like [file p.page].",
            ),
            ("human", "Context:\n{context}\n\nQuestion: {question}"),
        ]
    )

    print("RAG chat ready. Type a question (or 'exit').\n")

    while True:
        q = input("> ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break

        # --- Metrics timers ---
        t0 = time.perf_counter()

        # 1) Retrieval
        t_retr_start = time.perf_counter()
        docs = retriever.invoke(q)
        t_retr = time.perf_counter() - t_retr_start

        # 2) Prompt build
        t_ctx_start = time.perf_counter()
        context = format_docs(docs)
        msgs = prompt.format_messages(context=context, question=q)
        t_prompt = time.perf_counter() - t_ctx_start

        # 3) LLM streaming (TTFT + total gen)
        t_llm_start = time.perf_counter()
        first_token_at = None

        answer_text = ""
        print("\n--- Answer ---")
        for chunk in llm.stream(msgs):
            # chunk is an AIMessageChunk
            delta = getattr(chunk, "content", "") or ""
            if delta:
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                print(delta, end="", flush=True)
                answer_text += delta

        t_llm_total = time.perf_counter() - t_llm_start
        ttft = (first_token_at - t_llm_start) if first_token_at is not None else None

        t_total = time.perf_counter() - t0

        # --- Metrics output ---
        print("\n\n--- Metrics ---")
        print(f"Retrieved docs: {len(docs)}")
        print(f"Retrieval time: {t_retr:.3f}s")
        print(f"Prompt build time: {t_prompt:.3f}s")
        if ttft is None:
            print("TTFT: (no tokens received)")
        else:
            print(f"TTFT (LLM): {ttft:.3f}s")
        print(f"LLM total time: {t_llm_total:.3f}s")
        print(f"End-to-end time: {t_total:.3f}s")

        # rough throughput (chars/sec)
        if t_llm_total > 0:
            cps = len(answer_text) / t_llm_total
            print(f"Throughput (chars/sec): {cps:.1f}")

        # Optional: show sources used
        print("\nSources:")
        for i, d in enumerate(docs, start=1):
            src = d.metadata.get("source_file", "unknown")
            page0 = d.metadata.get("page", None)
            page = (page0 + 1) if isinstance(page0, int) else "?"
            print(f"  {i}. {src} p.{page}")

        print()  # spacer


if __name__ == "__main__":
    main()