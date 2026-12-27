from openai import OpenAI

# Connect to OpenAI
client = OpenAI()

# Our sample sentences
sentences = [
    "Cloud SQL is a managed database service",
    "Google provides managed relational databases",
    "I like eating pizza"
]

# Generate embeddings
response = client.embeddings.create(
    model="text-embedding-3-small",
    input=sentences
)

print(response)
# Display results
for item in response.data:
    print("Vector dimensions:", len(item.embedding))
    print("First 10 numbers:", item.embedding[:10])
    print("------------------------")
