import re
from pathlib import Path
import chromadb
from deepface import DeepFace

BASE_DIR = Path(__file__).resolve().parent
PHOTOS_DIR = BASE_DIR / "photos"
DB_DIR = BASE_DIR / "face_db"
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MODEL_NAME = "Facenet512"

chroma_client = chromadb.PersistentClient(path=str(DB_DIR))
collection = chroma_client.get_or_create_collection(
    name="family_faces",
    metadata={"hnsw:space": "cosine"},
)

def person_from_filename(path: Path) -> str:
    # "vaibhav.jpg" -> "vaibhav"
    # "vaibhav (2).jpg" -> "vaibhav"
    # "amy_1.png" -> "amy"
    stem = path.stem.strip().lower()
    person = re.split(r"[\s_\-\(]+", stem)[0]
    return person or "unknown"

def enroll_all():
    if not PHOTOS_DIR.exists():
        print(f"Folder not found: {PHOTOS_DIR}")
        return

    files = sorted(p for p in PHOTOS_DIR.iterdir() if p.suffix.lower() in SUPPORTED_EXTS)
    if not files:
        print(f"No images found in {PHOTOS_DIR}")
        return

    for img_path in files:
        doc_id = str(img_path.resolve())
        if collection.get(ids=[doc_id])["ids"]:
            print(f"Skipping (already enrolled): {img_path.name}")
            continue

        person_name = person_from_filename(img_path)
        try:
            objs = DeepFace.represent(
                img_path=str(img_path),
                model_name=MODEL_NAME,
                enforce_detection=True,
            )
        except ValueError:
            print(f"Skipping (no face detected): {img_path.name}")
            continue

        embedding = objs[0]["embedding"]
        collection.add(
            ids=[doc_id],
            embeddings=[embedding],
            metadatas=[{"person": person_name, "filename": img_path.name}],
        )
        print(f"Enrolled: {img_path.name} -> person='{person_name}'")

if __name__ == "__main__":
    enroll_all()