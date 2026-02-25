from parsing import parse_documents
from ingest import chunk_documents, init_pinecone, embed_and_upload
from user import chat

def ingest_pipeline():
    parsed_documents = parse_documents("documents")
    documents = chunk_documents(parsed_documents)
    index = init_pinecone()
    embed_and_upload(index, documents)

def main():
    print("1. Ingest Documents")
    print("2. Start Chat")
    choice = input("Choose option: ")

    if choice == "1":
        ingest_pipeline()
    elif choice == "2":
        index = init_pinecone()
        chat(index)
    else:
        print("Invalid choice")

if __name__ == "__main__":
    main()