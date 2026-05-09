from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
import numpy as np
import faiss
import ollama

# -----------------------------------
# STEP 1: Large document
# -----------------------------------

text = """
My name is Rohit Sharma, and I am a software engineer with a strong interest in backend development, scalable systems, and problem-solving. I graduated with a Bachelor of Engineering in Information Technology from the Institute of Engineering and Technology (IET DAVV), Indore, in 2023 with a CGPA of 7.8. Since December 2023, I have been working at Cognizant as a backend developer based in Hyderabad.

At Cognizant, I have worked on enterprise-level applications and data-processing systems for large clients. My work mainly involves developing REST APIs using Java and Spring Boot, handling JSON-based data flows, writing Oracle database scripts, and building scalable backend services. I also worked on a processor that handled invoice files in multiple formats and optimized them for cloud storage. One of the valuable experiences in my career has been working on region-specific solutions for PepsiCo data while maintaining strict confidentiality and client standards.

Apart from my professional work, I enjoy building personal projects to strengthen my technical skills. One of my notable projects is ANSWERLY, a web application inspired by Quora where users can ask questions, post answers, and interact through comments. I designed the application using Java, Spring Boot, MySQL, and SOLID design principles while managing complex entity relationships between users, questions, answers, and comments.

I am also deeply interested in system design and modern backend technologies. I have explored Redis for location tracking, Kafka for asynchronous communication, WebSockets with STOMP for real-time notifications, Docker for containerization, and Kubernetes for orchestration. Recently, I have also been learning cloud and DevOps technologies with the goal of becoming highly skilled in scalable distributed systems and cloud-native application development.

Problem-solving and continuous learning are important parts of my journey. I have participated in competitions like Google HashCode and HackWithInfy, where I earned a pre-placement interview opportunity for Infosys’s Digital Specialist Engineer role. I enjoy learning deeply about Java internals, collections, multithreading, Spring Security, microservices, and system architecture.

I am someone who enjoys taking ownership, learning new technologies quickly, and working in challenging environments. I am especially excited about opportunities where I can contribute to impactful products, solve real-world engineering problems, and continue growing as a software engineer.
"""

# -----------------------------------
# STEP 2: Chunking
# -----------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

chunks = splitter.split_text(text)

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

# -----------------------------------
# STEP 6: User query
# -----------------------------------

query = "where rohit completed his studies?"

# Generate query embedding
query_embedding = model.encode([query])

query_vector = np.array(query_embedding).astype("float32")

# -----------------------------------
# STEP 7: Retrieve relevant chunks
# -----------------------------------

k = 4

distances, indices = index.search(query_vector, k)

retrieved_chunks = []

for i in indices[0]:
    retrieved_chunks.append(chunks[i])

context = "\n".join(retrieved_chunks)

print("\nRetrieved Context:\n")
print(context)

# -----------------------------------
# STEP 8: Create prompt
# -----------------------------------

prompt = f"""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{query}
"""

# -----------------------------------
# STEP 9: Send to local LLM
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
# STEP 10: Print answer
# -----------------------------------

print("\nFinal Answer:\n")

print(response["message"]["content"])