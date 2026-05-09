from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

# Load local embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Sample documents
documents = [
    "LangChain is a framework for building LLM applications.",
    "FAISS is a library for efficient similarity search.",
    "OpenAI provides powerful language models.",
    "Python is widely used in AI and machine learning.",
    "Arxiv contains research papers on artificial intelligence.",
    "My name is rohit and I am a software engineer."
]

# Generate embeddings
document_embeddings = model.encode(documents)

print(f"Document embeddings generated. {document_embeddings}")

# Convert to float32
embedding_matrix = np.array(document_embeddings).astype("float32")

print(f"Document embeddings matrix. {embedding_matrix}")

# Create FAISS index
dimension = embedding_matrix.shape[1]

index = faiss.IndexFlatL2(dimension)

# Add embeddings to index
index.add(embedding_matrix)

print(f"Total documents indexed: {index.ntotal}")

# User query
query = " what does rohit do?"

# Generate query embedding
query_embedding = model.encode([query])

query_vector = np.array(query_embedding).astype("float32")

# Search nearest vectors
k = 2

distances, indices = index.search(query_vector, k)
print (f"Distances: {distances}\n")
print (f"Indices: {indices}\n")
print("\nTop matching documents:\n")

for i in indices[0]:
    print(documents[i])