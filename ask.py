from pathlib import Path
from dotenv import load_dotenv
from google import genai
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "chroma_db"
MODEL_NAME = "gemini-3.5-flash-lite"

client = genai.Client()
chroma_client = chromadb.PersistentClient(path=str(DB_DIR))
embed_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

collection = chroma_client.get_or_create_collection(
    name="family_photos",
    embedding_function=embed_fn,
)

def search_photos(question: str, k: int = 3):
    results = collection.query(query_texts=[question], n_results=k)
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    distances = results["distances"][0]

    if not docs:
        print("No photos found in ChromaDB. Run ingest.py first.")
        return

    print("\n--- Top ChromaDB Matches (Before Gemini) ---")
    blocks = []
    for i, (doc, meta, dist) in enumerate(zip(docs, metas, distances), start=1):
        print(f"{i}. {meta['filename']} (distance: {dist:.3f})")
        blocks.append(
            f"[{i}] filename: {meta['filename']} | path: {meta['path']}\nCaption: {doc}"
        )

    prompt = (
        "You are a helpful family photo finder. "
        "Using ONLY the retrieved photo captions below, answer the user's question, "
        "list the best matching filenames, and briefly explain why.\n\n"
        f"Question: {question}\n\n"
        "Retrieved photos:\n" + "\n".join(blocks)
    )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
    )
    print("\n--- Gemini Answer ---")
    print(response.text)

if __name__ == "__main__":
    while True:
        q = input("\nAsk about your photos (or 'exit'): ").strip()
        if not q or q.lower() == "exit":
            break
        search_photos(q)