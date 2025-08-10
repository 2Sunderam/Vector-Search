import faiss
import json
import numpy as np
import google.generativeai as genai
from config import GOOGLE_API_KEY, EMBED_MODEL, INDEX_FILE, METADATA_FILE

# Configure Gemini
genai.configure(api_key=GOOGLE_API_KEY)

# Load FAISS index
index = faiss.read_index(INDEX_FILE)

# Load metadata
with open(METADATA_FILE, "r") as f:
    metadata = json.load(f)

# Create embedding for query
def get_embedding(text):
    result = genai.embed_content(model=EMBED_MODEL, content=text)
    return np.array(result["embedding"], dtype="float32")

query = "function to multiply two numbers"
query_vector = get_embedding(query).reshape(1, -1)

# Search FAISS
k = 2
distances, ids = index.search(query_vector, k)

# Retrieve metadata for results
for idx, dist in zip(ids[0], distances[0]):
    if idx == -1:
        continue
    print(f"Match (distance {dist:.4f}):")
    print(json.dumps(metadata[idx], indent=2))
