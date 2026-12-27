from pathlib import Path
from dotenv import load_dotenv
from PIL import Image
from google import genai
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
PHOTOS_DIR = BASE_DIR / "photos"
DB_DIR = BASE_DIR / "chroma_db"
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

client = genai.Client()
chroma_client = chromadb.PersistentClient(path=str(DB_DIR))
embed_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

collection = chroma_client.get_or_create_collection(
    name="family_photos",
    embedding_function=embed_fn,
)

PROMPT = (
    "Describe this family photo in 3-5 concise sentences for search. "
    "Include people count, clothing/colors, setting, objects/food, activity, and any visible text."
)

def main():
    files = sorted(p for p in PHOTOS_DIR.iterdir() if p.suffix.lower() in SUPPORTED_EXTS)
    if not files:
        print(f"No images found in {PHOTOS_DIR}")
        return

    for img_path in files:
        doc_id = str(img_path)
        if collection.get(ids=[doc_id])["ids"]:
            print(f"Skipping (already saved): {img_path.name}")
            continue

        image = Image.open(img_path)
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[image, PROMPT],
        )
        caption = (response.text or "").strip()

        collection.add(
            ids=[doc_id],
            documents=[caption],
            metadatas=[{"filename": img_path.name, "path": doc_id}],
        )
        print(f"Saved: {img_path.name} -> {caption[:80]}...")

if __name__ == "__main__":
    main()