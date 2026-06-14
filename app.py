import yaml

from langchain_ollama import ChatOllama

from chat import with_memory
from rag import create_rag_chain
from vector_store import create_vector_store


with open("config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

vector_store = create_vector_store(config)

retriever = vector_store.as_retriever(
    search_kwargs={
        "k": config["retriever"]["top_k"]
    }
)

llm = ChatOllama(
    model=config["llm"]["model"],
    base_url=config["llm"]["base_url"],
    temperature=config["llm"]["temperature"],
    num_ctx=config["llm"]["num_ctx"],
)

rag_chain = create_rag_chain(
    llm,
    retriever,
)

chat_chain = with_memory(
    rag_chain
)

session_id = "default"

while True:
    question = input("> ")

    if question.lower() in {"exit", "quit"}:
        break

    response = chat_chain.invoke(
        {"input": question},
        config={
            "configurable": {
                "session_id": session_id
            }
        },
    )

    print()
    print(response["answer"])

    print("\nИсточники:")

    for index, doc in enumerate(response["context"], start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")

        print(f"\n[{index}] {source}")

        if page is not None:
            print(f"Страница: {page + 1}")

        print("Фрагмент:")
        print(doc.page_content[:500])

    print()