from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from app.config import settings

# This dictionary will store session histories in memory.
# In a production app, you would replace this with a Redis database.
store = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """
    Retrieves or creates a chat history for a specific session.
    """
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    
    # Optional: Logic to trim history if it gets too long
    # This keeps the context window within the limit set in config.py
    messages = store[session_id].messages
    if len(messages) > settings.MEMORY_WINDOW_SIZE * 2:
        store[session_id].messages = messages[-(settings.MEMORY_WINDOW_SIZE * 2):]
        
    return store[session_id]

def clear_history(session_id: str):
    """Utility to reset a conversation."""
    if session_id in store:
        del store[session_id]
        