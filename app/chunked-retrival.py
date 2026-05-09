from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
import numpy as np
import faiss

# -----------------------------------
# STEP 1: Large document
# -----------------------------------

text = """
This project idea involves building a conversational querying bot through
a Streamlit interface. Advanced NLP techniques can be leveraged to 
extract and retrieve information efficiently from web-based documents,
enhancing user access to relevant textual content.

You can start by importing necessary libraries and initializing Streamlit
to build interactive web applications. Then, load documents from a web 
source using the `WebBaseLoader`, fetching a corpus of textual data for 
subsequent processing. The loaded documents can be split into smaller 
chunks for efficient processing using `RecursiveCharacterTextSplitter`,
which helps manage large volumes of text data. The textual data must
be converted into numerical embeddings using `OllamaEmbeddings`. 
The embeddings are stored and managed using `FAISS`, a library for
efficient similarity search and clustering dense vectors, enabling
ast retrieval of similar documents. Users are prompted to input queries through a Streamlit interface. The project constructs a retrieval chain that compares user queries with document embeddings to identify the most relevant documents or document chunks. The retrieval chain finds relevant documents or chunks and generates a response based on the user input. The response is displayed to the user through the Streamlit interface, along with relevant document chunks for further exploration, providing an interactive experience for accessing and analyzing textual content.

You can use this project code to conduct conversational queries and retrieve relevant information from a corpus of textual information on the web. 
"""

# -----------------------------------
# STEP 2: Chunking
# -----------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=30
)

chunks = splitter.split_text(text)

print("\nGenerated Chunks:\n")

for i, chunk in enumerate(chunks):
    print(f"Chunk {i+1}:")
    print(chunk)
    print("-" * 50)

# -----------------------------------
# STEP 3: Load embedding model
# -----------------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------------
# STEP 4: Generate chunk embeddings
# -----------------------------------

chunk_embeddings = model.encode(chunks)

embedding_matrix = np.array(chunk_embeddings).astype("float32")

# -----------------------------------
# STEP 5: Create FAISS index
# -----------------------------------

dimension = embedding_matrix.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(embedding_matrix)

print(f"\nTotal chunks indexed: {index.ntotal}")

# -----------------------------------
# STEP 6: User query
# -----------------------------------

query = "what we shoud use to convert text data ?"

# Generate query embedding
query_embedding = model.encode([query])

query_vector = np.array(query_embedding).astype("float32")

# -----------------------------------
# STEP 7: Similarity search
# -----------------------------------

k = 2

distances, indices = index.search(query_vector, k)

# -----------------------------------
# STEP 8: Print retrieved chunks
# -----------------------------------

print("\nTop Retrieved Chunks:\n")

for i in indices[0]:
    print(chunks[i])
    print("-" * 50)