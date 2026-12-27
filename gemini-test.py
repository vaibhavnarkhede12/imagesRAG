
from google import genai
import os
import time

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

for attempt in range(3):
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents="Explain RAG in three simple sentences."
        )

        print(response.text)
        break

    except Exception as e:
        print(f"Attempt {attempt + 1} failed: {e}")
        if attempt < 2:
            time.sleep(5 * (attempt + 1))
