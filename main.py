from parsing import parse_documents
from chunking import chunk_documents, init_pinecone, embed_and_upload
from user import chat

def ingest():
    parsed_documents = parse_documents("documents")
    documents = chunk_documents(parsed_documents)
    index = init_pinecone()
    embed_and_upload(index, documents)

def main():
    index = init_pinecone()
    chat(index)

if __name__ == "__main__":
    main()