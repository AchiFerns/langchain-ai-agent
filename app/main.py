import os
import shutil
from typing import Annotated
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from app.config import settings
from app.retrieval import retrieval_manager
from app.chain import AssistantChain

app = FastAPI(title=settings.PROJECT_NAME)

# Request model for the chat endpoint
class ChatRequest(BaseModel):
    user_input: str
    session_id: str

@app.get("/")
async def root():
    return {"message": f"Welcome to the {settings.PROJECT_NAME} API"}

@app.post("/upload")
async def upload_document(file: Annotated[UploadFile, File()]):
    """
    Endpoint to upload documents for RAG processing.
    """
    try:
        # 1. Save the file locally
        file_path = os.path.join(settings.UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # 2. Process and Index the document
        result_message = retrieval_manager.process_document(file_path)
        
        return {"status": "success", "message": result_message}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat")
async def chat(request: ChatRequest):
    """
    Main endpoint for interacting with the LangChain Agent.
    """
    try:
        # 1. Initialize the chain logic
        assistant = AssistantChain()
        executor = assistant.get_executor()
        
        # 2. Execute the agent with session history
        config = {"configurable": {"session_id": request.session_id}}
        response = executor.invoke(
            {"input": request.user_input}, 
            config=config
        )
        
        # The executor returns a dictionary containing 'output'
        return {
            "session_id": request.session_id,
            "response": response["output"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)