from pathlib import Path

import chromadb

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)


def create_embeddings(config):
    return HuggingFaceEmbeddings(
        model_name=config["embedding"]["model_name"],
        model_kwargs={
            "device": config["embedding"]["device"]
        },
        encode_kwargs={
            "normalize_embeddings": config["embedding"]["normalize_embeddings"]
        },
    )


def load_documents(data_dir):
    documents = []

    for file in Path(data_dir).rglob("*"):
        if not file.is_file():
            continue

        if file.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(file))
        elif file.suffix.lower() == ".docx":
            loader = Docx2txtLoader(str(file))
        elif file.suffix.lower() == ".txt":
            loader = TextLoader(str(file), encoding="utf-8")
        else:
            continue

        docs = loader.load()

        for doc in docs:
            doc.metadata["source"] = file.name

        documents.extend(docs)

    return documents


def create_vector_store(config):
    embeddings = create_embeddings(config)

    client = chromadb.PersistentClient(
        path=config["persist_dir"]
    )

    collection = client.get_or_create_collection(
        config["collection_name"]
    )

    vector_store = Chroma(
        client=client,
        collection_name=config["collection_name"],
        embedding_function=embeddings,
    )

    if collection.count() == 0:
        documents = load_documents(config["data_dir"])

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config["splitter"]["chunk_size"],
            chunk_overlap=config["splitter"]["chunk_overlap"],
        )

        chunks = splitter.split_documents(documents)

        vector_store.add_documents(chunks)

    return vector_store