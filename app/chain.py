from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage
from langchain_core.tools.retriever import create_retriever_tool
from app.config import settings
from app.retrieval import retrieval_manager
from app.tools import custom_tools 

class AssistantChain:
    def __init__(self):
        # 1. Initialize the LLM (Gemini)
        self.llm = ChatGoogleGenerativeAI(
            model=settings.GEMINI_MODEL,
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=0.7
        )

        # 2. Setup System Instructions
        self.system_message = (
            "You are a helpful AI Assistant. Use the provided tools and retrieval "
            "context to answer accurately. If you don't know the answer, say you don't know."
        )

        # 3. LangGraph Built-in Memory
        # It automatically saves history based on a unique thread/session ID.
        self.memory = MemorySaver()

    def get_executor(self):
        """Creates the agent dynamically so it can detect newly uploaded PDFs."""
        
        # 4. Pull the latest tools (including newly indexed RAG documents)
        current_tools = custom_tools.copy()
        retriever = retrieval_manager.get_retriever()
        
        if retriever:
            # The import has been moved to the top of the file!
            retrieval_tool = create_retriever_tool(
                retriever,
                "search_documents",
                "Use this tool to search for information in the uploaded PDFs or notes."
            )
            current_tools.append(retrieval_tool)

        # 5. Build the modern LangChain Agent
        # Note: In the newest version, the parameter is 'system_prompt'
        agent = create_agent(
            model=self.llm, 
            tools=current_tools, 
            system_prompt=self.system_message, 
            checkpointer=self.memory
        )

        # 6. Wrapper to keep compatibility with our existing FastAPI main.py
        class ExecutorWrapper:
            def __init__(self, runnable_agent):
                self.agent = runnable_agent

            def invoke(self, input_dict, config):
                user_input = input_dict["input"]
                session_id = config["configurable"]["session_id"]
                
                # LangGraph uses 'thread_id' instead of 'session_id' to track history
                lg_config = {"configurable": {"thread_id": session_id}}
                
                # Run the graph
                result = self.agent.invoke(
                    {"messages": [HumanMessage(content=user_input)]},
                    config=lg_config
                )
                
                # Return the final string response exactly as main.py expects it
            
                raw_content = result["messages"][-1].content
                if isinstance(raw_content, list):
                    clean_text = raw_content[0].get("text", str(raw_content))
                else:
                    clean_text = raw_content
                    
                return {"output": clean_text}

        return ExecutorWrapper(agent)

# Global instance
assistant_brain = AssistantChain()