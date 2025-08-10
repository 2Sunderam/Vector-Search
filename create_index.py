import faiss
import json
import numpy as np
import google.generativeai as genai
from config import GOOGLE_API_KEY, EMBED_MODEL, INDEX_FILE, METADATA_FILE

# Configure Gemini
genai.configure(api_key=GOOGLE_API_KEY)

# Data to index
with open('dataset.json', 'r') as f:
    documents = json.load(f)

# Create embeddings
def get_embedding(text):
    result = genai.embed_content(model=EMBED_MODEL, content=text)
    return np.array(result["embedding"], dtype="float32")

vectors = []
metadata = []

for doc in documents:
    emb = get_embedding(doc["text"])
    vectors.append(emb)
    metadata.append(doc)

# Create FAISS index
embedding_dim = len(vectors[0])
index = faiss.IndexFlatL2(embedding_dim)
index.add(np.array(vectors))

# Save FAISS index
faiss.write_index(index, INDEX_FILE)

# Save metadata as JSON
with open(METADATA_FILE, "w") as f:
    json.dump(metadata, f, indent=2)

print(f"Indexed {len(vectors)} items into {INDEX_FILE}")
print(f"Metadata stored in {METADATA_FILE}")
