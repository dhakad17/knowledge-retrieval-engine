from langchain_text_splitters import RecursiveCharacterTextSplitter

# Sample large text
text = """
You can create a knowledge retrieval engine using various tools. 
First, employ tools for querying databases like Wikipedia and Arxiv to 
retrieve information from these valuable sources. Next, write the code 
to load documents from a web-based repository and split them into
manageable chunks for processing. These chunks could then be transformed
into vectors using FAISS (Facebook AI Similarity Search) and OpenAI
embeddings.

To make the project even more robust, you can create specialized tools
tailored for querying Wikipedia and Arxiv and a custom tool designed
specifically for LangSmith information retrieval. Then, you can assemble
 these tools into an intelligent agent using OpenAI's language model
(LLM) along with Langchain.

Once the agent is up and running, you can invoke it with specific
queries such as 'Tell me about Langsmith.' Based on the questions,
it would retrieve relevant information from the respective sources and 
generate insightful responses using the language model. The project
 would serve as a valuable resource, providing users with the 
information they need from multiple sources like Wikipedia and Arxiv.
"""

# Create text splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=70,
    chunk_overlap=20
)

# Split text into chunks
chunks = splitter.split_text(text)

# Print chunks
for i, chunk in enumerate(chunks):
    print(f"\nChunk {i+1}:\n")
    print(chunk)