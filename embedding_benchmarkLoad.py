from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import torch

try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings


OUTPUT_FILE = Path("embedding_benchmark_results.json")
PERSIST_ROOT = Path("chroma_benchmark")

TOP_K = 5
RETRIEVAL_RUNS = 3

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

QUERIES = [
    "Что такое ОКС?",
    "Что такое ИМбпST?",
    "Что такое ЧКВ?",
    "Какие критерии диагностики инфаркта миокарда?",
    "Какие клинические варианты нестабильной стенокардии существуют?",
    "Какие причины повышения тропонина не связаны с инфарктом?",
    "Через какое время после ишемии повышается тропонин?",
    "Какие пороговые значения подъема ST используются для диагностики?",
    "Какие существуют инвазивные стратегии лечения и чем они отличаются по срокам выполнения?",
    "Каковы критерии инфаркта миокарда 1-го и 2-го типа?",
]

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
class QueryResult:
    query: str
    retrieval_time_sec_avg: float
    top_chunks: list[RetrievedChunk]


@dataclass
class ModelResult:
    label: str
    model_name: str
    query_results: list[QueryResult]


def make_embeddings(model_name: str) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )


def format_text(text: str, limit: int = 350) -> str:
    cleaned = " ".join(text.split())
    return cleaned[:limit] + ("..." if len(cleaned) > limit else "")


def load_vectorstore(
    model_name: str,
    persist_dir: Path,
) -> Chroma:
    if not persist_dir.exists():
        raise FileNotFoundError(
            f"База данных не найдена: {persist_dir.resolve()}"
        )

    embeddings = make_embeddings(model_name)

    return Chroma(
        persist_directory=str(persist_dir),
        embedding_function=embeddings,
    )


def retrieve_top_chunks(
    vectorstore: Chroma,
    query: str,
) -> list[RetrievedChunk]:

    results = vectorstore.similarity_search_with_score(
        query,
        k=TOP_K,
    )

    chunks: list[RetrievedChunk] = []

    for rank, (document, score) in enumerate(results, start=1):

        metadata = document.metadata or {}

        chunks.append(
            RetrievedChunk(
                rank=rank,
                source=metadata.get("source"),
                page=metadata.get("page"),
                score=float(score) if score is not None else None,
                text=format_text(document.page_content),
            )
        )

    return chunks


def benchmark_model(
    model_label: str,
    model_name: str,
) -> ModelResult:

    persist_dir = (
        PERSIST_ROOT
        / model_label.replace("/", "_").replace(" ", "_")
    )

    vectorstore = load_vectorstore(
        model_name=model_name,
        persist_dir=persist_dir,
    )

    query_results: list[QueryResult] = []

    for query in QUERIES:

        retrieval_times: list[float] = []
        top_chunks: list[RetrievedChunk] = []

        for run_index in range(RETRIEVAL_RUNS):

            start_time = time.perf_counter()

            current_chunks = retrieve_top_chunks(
                vectorstore,
                query,
            )

            retrieval_times.append(
                time.perf_counter() - start_time
            )

            if run_index == 0:
                top_chunks = current_chunks

        query_results.append(
            QueryResult(
                query=query,
                retrieval_time_sec_avg=round(
                    sum(retrieval_times)
                    / len(retrieval_times),
                    4,
                ),
                top_chunks=top_chunks,
            )
        )

    return ModelResult(
        label=model_label,
        model_name=model_name,
        query_results=query_results,
    )


def print_results(
    results: list[ModelResult],
) -> None:

    print("\nEmbedding benchmark results")
    print("=" * 120)
    print(f"Device: {DEVICE}")
    print(f"Top K: {TOP_K}")
    print(f"Retrieval runs: {RETRIEVAL_RUNS}")
    print("=" * 120)

    for result in results:

        print(f"\nMODEL: {result.label}")
        print(f"HF MODEL: {result.model_name}")

        for query_result in result.query_results:

            print("\n" + "=" * 80)
            print(f"QUERY: {query_result.query}")
            print(
                f"AVG RETRIEVAL TIME: "
                f"{query_result.retrieval_time_sec_avg:.4f} sec"
            )

            print("-" * 80)

            for chunk in query_result.top_chunks:

                source = chunk.source or "unknown"

                page = (
                    "?"
                    if chunk.page is None
                    else str(chunk.page)
                )

                score = (
                    "?"
                    if chunk.score is None
                    else f"{chunk.score:.6f}"
                )

                print(
                    f"{chunk.rank}. "
                    f"score={score} "
                    f"| page={page} "
                    f"| source={source}"
                )

                print(f"   {chunk.text}")
                print()

        print("=" * 120)


def save_results(
    results: list[ModelResult],
    output_file: Path,
) -> None:

    payload = {
        "timestamp": datetime.now().isoformat(
            timespec="seconds"
        ),
        "device": DEVICE,
        "top_k": TOP_K,
        "retrieval_runs": RETRIEVAL_RUNS,
        "queries": QUERIES,
        "results": [],
    }

    for model_result in results:

        payload["results"].append(
            {
                "label": model_result.label,
                "model_name": model_result.model_name,
                "query_results": [
                    {
                        "query": query_result.query,
                        "retrieval_time_sec_avg": (
                            query_result.retrieval_time_sec_avg
                        ),
                        "top_chunks": [
                            asdict(chunk)
                            for chunk in query_result.top_chunks
                        ],
                    }
                    for query_result
                    in model_result.query_results
                ],
            }
        )

    output_file.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:

    results: list[ModelResult] = []

    for model in EMBEDDING_MODELS:

        print(
            f"\nProcessing {model['label']} ..."
        )

        try:
            result = benchmark_model(
                model_label=model["label"],
                model_name=model["model_name"],
            )

            results.append(result)

        except Exception as ex:
            print(
                f"Error for {model['label']}: {ex}"
            )

    print_results(results)

    save_results(
        results,
        OUTPUT_FILE,
    )

    print(
        f"\nResults saved to:"
        f"\n{OUTPUT_FILE.resolve()}"
    )


if __name__ == "__main__":
    main()