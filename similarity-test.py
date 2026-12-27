
from sentence_transformers import SentenceTransformer
import numpy as np

# Load our local embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

sentences = [
    "Cloud SQL is a managed database service",
    "Google provides managed relational databases",
    "I like eating pizza"
]

# Generate vectors
embeddings = model.encode(sentences)

# Calculate cosine similarity
def cosine_similarity(a, b):
    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

# Compare every pair
for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):

        similarity = cosine_similarity(
            embeddings[i],
            embeddings[j]
        )

        print("\nSentence 1:", sentences[i])
        print("Sentence 2:", sentences[j])
        print("Similarity:", round(float(similarity), 4))
