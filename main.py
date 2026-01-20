import os
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA
from dotenv import load_dotenv
import os
load_dotenv()

# 2. Load your PDF (Add your file path here)
print("Loading PDF...")
loader = PyPDFLoader("research_paper.pdf")
data = loader.load()

# 3. Split text into chunks (2026 Best Practice: 1000 char chunks)
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = text_splitter.split_documents(data)

# 4. Create Embeddings (Using a lightweight local model)
print("Creating Embeddings...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 5. Store in FAISS (Vector Database)
vectorstore = FAISS.from_documents(chunks, embeddings)

# 6. Setup the LLM (Using Llama 3.1 via Groq)
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

# 7. Create the RAG Chain
rag_chain = RetrievalQA.from_chain_type(
    llm=llm, chain_type="stuff", retriever=vectorstore.as_retriever()
)

# 8. Ask a question
print("\n--- AI Chatbot Ready ---")
while True:
    query = input("\nAsk a question about your PDF (or type 'exit'): ")
    if query.lower() == 'exit':
        break
    response = rag_chain.invoke(query)
    print(f"\nAI Response: {response['result']}")