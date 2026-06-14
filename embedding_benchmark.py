from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings


DATA_DIR = Path("data")
OUTPUT_FILE = Path("embedding_benchmark_results.json")
PERSIST_ROOT = Path("chroma_benchmark")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 150
TOP_K = 5
RETRIEVAL_RUNS = 2

QUERY_TEXT = "Что такое ОКС?"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EMBEDDING_MODELS = [
    {
        "label": "Qwen3-Embedding-0.6B",
        "model_name": "Qwen/Qwen3-Embedding-0.6B",
    },
    {
        "label": "Granite-Embedding-311M-R2",
        "model_name": "ibm-granite/granite-embedding-311m-multilingual-r2",
    },
    {
        "label": "BGE-M3",
        "model_name": "BAAI/bge-m3",
    },
    {
        "label": "paraphrase-multilingual-mpnet-base-v2",
        "model_name": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    },
]


@dataclass
class RetrievedChunk:
    rank: int
    source: str | None
    page: int | None
    score: float | None
    text: str


@dataclass
class ModelResult:
    label: str
    model_name: str
    documents: int
    chunks: int
    build_time_sec: float
    retrieval_time_sec_avg: float
    top_chunks: list[RetrievedChunk]


def load_documents(data_dir: Path) -> list[Any]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Папка не найдена: {data_dir.resolve()}")

    loader = PyPDFDirectoryLoader(str(data_dir))
    documents = loader.load()

    if not documents:
        raise ValueError(f"В папке {data_dir.resolve()} не найдено PDF-файлов")

    return documents


def split_documents(documents: list[Any]) -> list[Any]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(documents)


def make_embeddings(model_name: str) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )


def format_text(text: str, limit: int = 350) -> str:
    cleaned = " ".join(text.split())
    return cleaned[:limit] + ("..." if len(cleaned) > limit else "")


def build_vectorstore(chunks: list[Any], embeddings: HuggingFaceEmbeddings, persist_dir: Path) -> Chroma:
    if persist_dir.exists():
        shutil.rmtree(persist_dir)

    persist_dir.mkdir(parents=True, exist_ok=True)

    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(persist_dir),
    )


def retrieve_top_chunks(vectorstore: Chroma, query: str) -> list[RetrievedChunk]:
    results = vectorstore.similarity_search_with_score(query, k=TOP_K)

    top_chunks: list[RetrievedChunk] = []
    for index, (document, score) in enumerate(results, start=1):
        metadata = document.metadata or {}
        top_chunks.append(
            RetrievedChunk(
                rank=index,
                source=metadata.get("source"),
                page=metadata.get("page"),
                score=float(score) if score is not None else None,
                text=format_text(document.page_content),
            )
        )
    return top_chunks


def benchmark_model(model_label: str, model_name: str, chunks: list[Any]) -> ModelResult:
    embeddings = make_embeddings(model_name)
    persist_dir = PERSIST_ROOT / model_label.replace("/", "_").replace(" ", "_")

    start_build = time.perf_counter()
    vectorstore = build_vectorstore(chunks, embeddings, persist_dir)
    build_time = time.perf_counter() - start_build

    retrieval_times: list[float] = []
    top_chunks: list[RetrievedChunk] = []

    for run_index in range(RETRIEVAL_RUNS):
        start_retrieval = time.perf_counter()
        current_chunks = retrieve_top_chunks(vectorstore, QUERY_TEXT)
        retrieval_times.append(time.perf_counter() - start_retrieval)

        if run_index == 0:
            top_chunks = current_chunks

    return ModelResult(
        label=model_label,
        model_name=model_name,
        documents=len({chunk.metadata.get("source") for chunk in chunks}),
        chunks=len(chunks),
        build_time_sec=round(build_time, 4),
        retrieval_time_sec_avg=round(sum(retrieval_times) / len(retrieval_times), 4),
        top_chunks=top_chunks,
    )


def print_results(results: list[ModelResult]) -> None:
    print("\nEmbedding benchmark results")
    print("=" * 120)
    print(f"Device: {DEVICE}")
    print(f"Query: {QUERY_TEXT}")
    print(f"Chunk size: {CHUNK_SIZE}, overlap: {CHUNK_OVERLAP}, top_k: {TOP_K}, retrieval runs: {RETRIEVAL_RUNS}")
    print("-" * 120)

    for result in results:
        print(f"\nModel: {result.label}")
        print(f"HF model: {result.model_name}")
        print(f"PDF files: {result.documents}")
        print(f"Chunks: {result.chunks}")
        print(f"Index build time: {result.build_time_sec:.4f} sec")
        print(f"Retriever avg time: {result.retrieval_time_sec_avg:.4f} sec")
        print("Top relevant chunks:")
        for chunk in result.top_chunks:
            source = chunk.source or "unknown"
            page = "?" if chunk.page is None else str(chunk.page)
            score = "?" if chunk.score is None else f"{chunk.score:.6f}"
            print(f"  {chunk.rank}. score={score} | source={source} | page={page}")
            print(f"     {chunk.text}")
        print("-" * 120)


def save_results(results: list[ModelResult], output_file: Path) -> None:
    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "device": DEVICE,
        "query": QUERY_TEXT,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "top_k": TOP_K,
        "retrieval_runs": RETRIEVAL_RUNS,
        "results": [
            {
                **{
                    key: value
                    for key, value in asdict(result).items()
                    if key != "top_chunks"
                },
                "top_chunks": [asdict(chunk) for chunk in result.top_chunks],
            }
            for result in results
        ],
    }
    output_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    documents = load_documents(DATA_DIR)
    chunks = split_documents(documents)

    results: list[ModelResult] = []
    for model in EMBEDDING_MODELS:
        print(f"\nProcessing {model['label']} ...")
        result = benchmark_model(model["label"], model["model_name"], chunks)
        results.append(result)

    print_results(results)
    save_results(results, OUTPUT_FILE)
    print(f"\nResults saved to: {OUTPUT_FILE.resolve()}")


if __name__ == "__main__":
    main()
