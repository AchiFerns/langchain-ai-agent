import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from app.config import settings

class RetrievalManager:
    def __init__(self):
        """
        Initializes Local HuggingFace Embeddings.
        No API Key is required as the model runs on your CPU.
        """
        self.embeddings = HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL_NAME,
            cache_folder="./models", # Stores the model files locally in your project
            model_kwargs={'device': 'cpu'} 
        )
        self.vector_db_path = settings.VECTOR_STORE_PATH

    def process_document(self, file_path: str):
        """Load, split, and index a document into the local FAISS DB."""
        # 1. Load Document based on extension
        if file_path.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
        else:
            loader = TextLoader(file_path)
        
        documents = loader.load()

        # 2. Split Text into Chunks for better context retrieval
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=150
        )
        chunks = text_splitter.split_documents(documents)

        # 3. Create or Update the Local Vector Store
        faiss_index_file = os.path.join(self.vector_db_path, "index.faiss")
        
        if os.path.exists(faiss_index_file):
            vector_db = FAISS.load_local(
                self.vector_db_path, 
                self.embeddings, 
                allow_dangerous_deserialization=True
            )
            vector_db.add_documents(chunks)
        else:
            vector_db = FAISS.from_documents(chunks, self.embeddings)

        # 4. Save the updated index locally
        vector_db.save_local(self.vector_db_path)
        
        return f"Processed {len(chunks)} chunks from {os.path.basename(file_path)}."

    def get_retriever(self):
        """
        Returns a retriever interface for the LangChain Agent.
        Returns None if no documents have been indexed yet.
        """
        faiss_index_file = os.path.join(self.vector_db_path, "index.faiss")
        
        if not os.path.exists(faiss_index_file):
            return None
            
        vector_db = FAISS.load_local(
            self.vector_db_path, 
            self.embeddings, 
            allow_dangerous_deserialization=True
        )
        
        # 'k': 3 means the AI will look at the top 3 most relevant snippets
        return vector_db.as_retriever(search_kwargs={"k": 3})

# Create a single instance to be used by the FastAPI app and the Agent
retrieval_manager = RetrievalManager()