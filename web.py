from dataclasses_json import config
import streamlit as st
import yaml

from langchain_ollama import ChatOllama

from chat import with_memory
from rag import create_rag_chain
from vector_store import create_vector_store


@st.cache_resource
def create_chat_chain():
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
        config=config,
        llm=llm,
        base_retriever=retriever,
    )

    return with_memory(rag_chain)


st.set_page_config(
    page_title="Кардиологический ИИ-ассистент",
    layout="wide",
)

st.title("Кардиологический ИИ-ассистент")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "session_id" not in st.session_state:
    st.session_state.session_id = "web-session"

chat_chain = create_chat_chain()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Введите вопрос")

if question:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.spinner("Поиск ответа..."):
        with open("config.yaml", encoding="utf-8") as f:
            config = yaml.safe_load(f)
    
        llm = ChatOllama(
        model=config["llm"]["model"],
        base_url=config["llm"]["base_url"],
        temperature=config["llm"]["temperature"],
        num_ctx=config["llm"]["num_ctx"],
        )
        
        response = llm.invoke(question)
        answer = response

        # response = chat_chain.invoke(
        #     {"input": question},
        #     config={
        #         "configurable": {
        #             "session_id": st.session_state.session_id
        #         }
        #     },
        # )

        # answer = response["answer"]

        # sources = []

        # for doc in response["context"]:
        #     source = doc.metadata.get("source", "unknown")
        #     page = doc.metadata.get("page")

        #     if page is not None:
        #         source = f"{source} (стр. {page + 1})"

        #     if source not in sources:
        #         sources.append(source)

        # if sources:
        #     answer += "\n\n### Источники\n"
        #     answer += "\n".join(
        #         f"- {source}"
        #         for source in sources
        #     )

    with st.chat_message("assistant"):
        st.markdown(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
        }
    )