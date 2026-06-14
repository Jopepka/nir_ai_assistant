from langchain_community.cross_encoders import HuggingFaceCrossEncoder

from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker

from prompts import (
    QA_PROMPT,
    CONTEXTUALIZE_PROMPT,
)


def create_rag_chain(config, llm, base_retriever):
    cross_encoder = HuggingFaceCrossEncoder(
        model_name=config["retriever"]["reranker"]
    )
        
    reranker = CrossEncoderReranker(
        model=cross_encoder,
        top_n=config["retriever"]["top_rerank_k"]
    )

    retriever = ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=base_retriever
    )

    history_aware_retriever = create_history_aware_retriever(
        llm,
        retriever,
        CONTEXTUALIZE_PROMPT,
    )

    document_chain = create_stuff_documents_chain(
        llm,
        QA_PROMPT,
    )

    return create_retrieval_chain(
        history_aware_retriever,
        document_chain,
    )