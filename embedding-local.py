
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

sentences = [
    "Cloud SQL is a managed database service",
    "Google provides managed relational databases",
    "I like eating pizza"
]

# Convert sentences into embeddings
embeddings = model.encode(sentences)    

# Display results
for i, embedding in enumerate(embeddings):
    print("\nSentence:", sentences[i])
    print("Vector dimensions:", len(embedding))
    print("First 10 values:", embedding[:10])
