from pathlib import Path
from dotenv import load_dotenv
from PIL import Image
from google import genai
import chromadb
from deepface import DeepFace

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "face_db"
TARGET_IMAGE = Path(r"C:\\local-rag\\identify-photo\\photo2.jpg")

MODEL_NAME = "Facenet512"
GEMINI_MODEL = "gemini-3.5-flash-lite"  #
THRESHOLD = 0.30  # Cosine distance threshold for Facenet512

client = genai.Client()  #
chroma_client = chromadb.PersistentClient(path=str(DB_DIR))
collection = chroma_client.get_or_create_collection(
    name="family_faces",
    metadata={"hnsw:space": "cosine"},
)

def identify_photo(path: Path = TARGET_IMAGE):
    if not path.exists():
        print(f"File not found: {path}")
        return

    matched_person = None
    best_distance = None

    try:
        objs = DeepFace.represent(
            img_path=str(path),
            model_name=MODEL_NAME,
            enforce_detection=True,
        )
        query_embedding = objs[0]["embedding"]

        if collection.count() > 0:
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=1,
            )
            best_meta = results["metadatas"][0][0]
            best_distance = results["distances"][0][0]

            if best_distance <= THRESHOLD:
                matched_person = best_meta["person"]
            else:
                print(
                    f"No close local match (closest: {best_meta['person']}, "
                    f"distance: {best_distance:.3f} > {THRESHOLD}). Asking Gemini..."
                )
        else:
            print("Local face_db is empty. Asking Gemini...")
    except ValueError:
        print("No face detected locally. Asking Gemini...")

    image = Image.open(path)

    if matched_person:
        print(f"LOCAL MATCH: {matched_person} (distance: {best_distance:.3f})")
        prompt = (
            f"Our local family database identified this person as {matched_person}. "
            "Briefly describe in 2 sentences what they are doing and the setting."
        )
    else:
        prompt = (
            "This person was not found in my private local database. "
            "If this is a well-known public figure or celebrity, name them and say what they are known for. "
            "If you cannot recognize them as a public figure, clearly say you don't know who they are "
            "and briefly describe the photo instead."
        )

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[image, prompt],
    )
    print("\n--- Gemini Answer ---")
    print(response.text)

if __name__ == "__main__":
    identify_photo()