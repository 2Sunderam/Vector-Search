import os
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
EMBED_MODEL = "models/text-embedding-004"

INDEX_FILE = "faiss_index.bin"
METADATA_FILE = "metadata.json"
