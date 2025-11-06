from fastapi import FastAPI, Header, HTTPException, Depends
from script.graph.graph import cooking_agent_graph
from script.state.state import AgentState
from langchain_core.messages import HumanMessage
from typing import cast, Dict, Any
import os
from dotenv import load_dotenv

# Load environment variables (needed for the API key check)
load_dotenv()

app = FastAPI(title="Cooking Agent API (Stateful)")

# --- GLOBAL SESSION STORE ---
# In-memory dictionary to hold session state
SESSION_STORE: Dict[str, Any] = {}

# --- Security Configuration ---

# Get the secret API key from environment variables (using your variable name)
API_KEY = os.getenv("COOKING_AGENT_API_KEY") 

if not API_KEY:
    raise ValueError("COOKING_AGENT_API_KEY environment variable not set. API will not run securely.")

async def verify_api_key(x_api_key: str = Header(None)):
    """
    Dependency function to check for the correct API key in the request header.
    """
    if x_api_key is None or x_api_key != API_KEY:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API Key. Please provide a valid X-API-Key header."
        )
    return x_api_key

# --- API Endpoint ---

@app.post("/cook-guide", tags=["Agent"], dependencies=[Depends(verify_api_key)])
async def get_cooking_guide(
    query: str,
    session_id: str = Header(..., description="Unique ID to track conversation state"),
):
    """
    Endpoint to receive a query and return a structured cooking guide.
    It tracks conversation state using the required 'Session-ID' header.
    """
    try:
        # 1. LOAD PREVIOUS STATE or CREATE NEW STATE
        if session_id in SESSION_STORE:
            # Load existing state for a follow-up turn
            initial_state = SESSION_STORE[session_id]
            
            # Append the new user query to the history (crucial for context)
            initial_state['chat_history'].append(HumanMessage(content=query))
            
            # Update the 'query' field with the latest user input (used by router/search)
            initial_state['query'] = query 
            
            print(f"--- Loaded existing session: {session_id} with {len(initial_state['chat_history'])} messages ---")

        else:
            # Create a brand new session state
            raw_state_input = {
                "query": query,
                "chat_history": [HumanMessage(content=query)],
                "search_results": ""
            }
            initial_state = cast(AgentState, raw_state_input)
            print(f"--- Creating new session: {session_id} ---")
        
        # 2. INVOKE THE LANGGRAPH AGENT
        # The agent returns the updated state dictionary
        final_state = cooking_agent_graph.invoke(initial_state)
        
        # Extract the final AI response (last message in history)
        final_message_content = final_state["chat_history"][-1].content
        
        # 3. SAVE THE FINAL STATE
        SESSION_STORE[session_id] = final_state
        
        return {
            "query": query,
            "session_id": session_id,
            "guide": final_message_content,
        }
    
    except Exception as e:
        # Handle potential errors
        # In a real app, you might log the full traceback here
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {e}")

# Example of a usage guide endpoint (optional)
@app.get("/", include_in_schema=False)
def read_root():
    return {"message": "Welcome to the Cooking Agent API. Use the /docs endpoint for guide."}