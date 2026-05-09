from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import ollama

# -----------------------------------
# STEP 1: Load Web Document
# -----------------------------------

url = "https://neetcode.io/problems/kth-smallest-integer-in-bst/question?list=neetcode250"

loader = WebBaseLoader(url)

documents = loader.load()

# Extract text
text = documents[0].page_content

print("\nDocument Loaded Successfully\n")

# -----------------------------------
# STEP 2: Chunking
# -----------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_text(text)

print(f"Total chunks created: {len(chunks)}")

# -----------------------------------
# STEP 3: Embeddings
# -----------------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")

chunk_embeddings = model.encode(chunks)

embedding_matrix = np.array(chunk_embeddings).astype("float32")

# -----------------------------------
# STEP 4: FAISS Index
# -----------------------------------

dimension = embedding_matrix.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(embedding_matrix)

# -----------------------------------
# STEP 5: User Query
# -----------------------------------

query = "how we can solve this problem using java can we use priority queue ?"

query_embedding = model.encode([query])

query_vector = np.array(query_embedding).astype("float32")

# -----------------------------------
# STEP 6: Retrieval
# -----------------------------------

k = 3

distances, indices = index.search(query_vector, k)

retrieved_chunks = []

print("\nRetrieved Chunks:\n")

for i in indices[0]:
    print(chunks[i])
    print("-" * 50)
    retrieved_chunks.append(chunks[i])

# -----------------------------------
# STEP 7: Build Context
# -----------------------------------

context = "\n".join(retrieved_chunks)

# -----------------------------------
# STEP 8: Prompt
# -----------------------------------

prompt = f"""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{query}
"""

# -----------------------------------
# STEP 9: Ask Local LLM
# -----------------------------------

response = ollama.chat(
    model="mistral",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)

# -----------------------------------
# STEP 10: Final Answer
# -----------------------------------

print("\nFinal Answer:\n")

print(response["message"]["content"])