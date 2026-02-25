import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
import google.generativeai as genai

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

INDEX_NAME = "insurance-index"
EMBEDDING_MODEL = "all-mpnet-base-v2"
TOP_K = 8
MAX_CONTEXT_CHARS = 8000

embed_model = SentenceTransformer(EMBEDDING_MODEL)

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-2.5-flash")

def embed_query(query: str):
    enhanced_query = f"This question is about insurance policy conditions: {query}"
    return embed_model.encode(enhanced_query, convert_to_numpy=True).tolist()

def retrieve_contexts(index, query: str):
    query_vector = embed_query(query)

    results = index.query(
        vector=query_vector,
        top_k=TOP_K,
        include_metadata=True
    )

    contexts = []

    print("\n--- DEBUG SCORES ---")

    for match in results.get("matches", []):
        score = match.get("score", 0)
        print("Score:", score)

        metadata = match.get("metadata", {})

        if metadata.get("content"):
            contexts.append(metadata["content"])
    print("--------------------\n")

    return contexts[:3]


def generate_answer(query: str, contexts: list):
    context_text = "\n\n".join(contexts)

    if len(context_text) > MAX_CONTEXT_CHARS:
        context_text = context_text[:MAX_CONTEXT_CHARS]

    prompt = f"""
You are an insurance policy assistant.

Answer using only the provided context.

If the answer is expressed differently in the document,
rephrase it clearly but do not invent information.

If the question asks WHO, list the persons mentioned in the relevant clause.

If not found at all, say exactly:
"I could not find the answer in the document."

Context:
{context_text}

Question:
{query}
"""

    response = model.generate_content(
        prompt,
        generation_config={
            "temperature": 0.0,
            "max_output_tokens": 400
        }
    )

    return response.text.strip()


def chat(index):
    print("\nInsurance RAG Chatbot")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("You: ")

        if query.lower() == "exit":
            break

        contexts = retrieve_contexts(index, query)
        

        if not contexts:
            print("Bot: No relevant information found.\n")
            continue

        answer = generate_answer(query, contexts)

        print("\nBot:", answer, "\n")