install python 

python -m venv venv
.\venv\Scripts\Activate.ps1

pip install openai chromadb python-dotenv
pip install google-genai sentence-transformers

embedding_test.py

$env:OPENAI_API_KEY =
$env:GEMINI_API_KEY = ""

echo $env:OPENAI_API_KEY  
echo $env:GEMINI_API_KEY


python .\gemini-test.py