import os
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_tavily import TavilySearch # Ensure pip install langchain-tavily

load_dotenv()

@tool
def multiply(a: int, b: int) -> int:
    """Multiplies two integers together. Use this for math queries."""
    return a * b

# Use the new updated class
search_tool = TavilySearch(max_results=2)

custom_tools = [multiply, search_tool]