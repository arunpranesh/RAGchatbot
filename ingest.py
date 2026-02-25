import os
from datetime import datetime
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

INDEX_NAME = "insurance-index"
EMBEDDING_MODEL = "all-mpnet-base-v2"
DIMENSION = 768
BATCH_SIZE = 100


def chunk_documents(parsed_docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=300,
        separators=["\n\n", "\n", ". ", " "]
    )

    indexed_at = datetime.utcnow().isoformat()
    documents = []

    for item in parsed_docs:
        chunks = splitter.split_text(item["text"])

        for i, chunk in enumerate(chunks):
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "document_id": item["document_id"],
                        "policy_key": item["policy_key"],
                        "chunk_id": i,
                        "indexed_at": indexed_at
                    }
                )
            )

    print(f"Created {len(documents)} chunks.")
    return documents


def init_pinecone():
    pc = Pinecone(api_key=PINECONE_API_KEY)

    existing_indexes = [index.name for index in pc.list_indexes()]

    if INDEX_NAME not in existing_indexes:
        pc.create_index(
            name=INDEX_NAME,
            dimension=DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        print("Index created.")
    else:
        print("Using existing index.")

    return pc.Index(INDEX_NAME)


def embed_and_upload(index, documents):
    model = SentenceTransformer(EMBEDDING_MODEL)

    stats = index.describe_index_stats()
    if stats["total_vector_count"] > 0:
        print("Index already contains data. Skipping upload.")
        return

    texts = [doc.page_content for doc in documents]
    metadatas = [doc.metadata for doc in documents]

    vectors = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    pinecone_vectors = []

    for i, (vector, meta, chunk_text) in enumerate(zip(vectors, metadatas, texts)):
        vector_id = f"{meta['document_id']}-{meta['chunk_id']}"

        pinecone_vectors.append({
            "id": vector_id,
            "values": vector.tolist(),
            "metadata": {
                **meta,
                "content": chunk_text
            }
        })

    for i in range(0, len(pinecone_vectors), BATCH_SIZE):
        batch = pinecone_vectors[i:i + BATCH_SIZE]
        index.upsert(vectors=batch)

    print("Upload complete.")