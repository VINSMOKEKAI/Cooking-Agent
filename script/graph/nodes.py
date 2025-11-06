import os
from typing import cast, Dict, Any # <-- ADDED: Import cast and Dict for type hinting fix
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from script.state.state import AgentState
from script.tools.search import duckduckgo_search_tool
from dotenv import load_dotenv

load_dotenv()
# Note: Groq is initialized with the environment variable GROQ_API_KEY
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY", "")

# Initialize the LLM (using ChatGroq)
llm = ChatGroq(model="llama-3.1-8b-instant") 

def call_tool(state: AgentState):
    """
    Node: Calls the web search tool based on the user's query.
    """
    print("--- Calling Web Search Tool ---")
    
    # Construct a search query that covers all user needs
    search_query = f"recipe, ingredients, and health benefits for {state['query']}"
    
    # Execute the DuckDuckGo tool
    result = duckduckgo_search_tool.invoke(search_query)
    
    # Update the state with the raw search results
    return {"search_results": result}

def route_request(state: AgentState):
    """
    Node: Decides whether to call the search tool or generate a response immediately.
    FIX: MUST return a dictionary with the key 'next'.
    """
    print("--- Routing Request ---")
    
    # Check 1: If chat history has more than 1 message (it's a follow-up)
    # Check 2: If we have previous search results to talk about
    if len(state['chat_history']) > 1 and state.get('search_results'):
        # Follow-up turn: skip search and go straight to response
        print(">>> Decision: Continue Chat (Skipping Search)")
        return {"next": "continue_chat"} 
    else:
        # First request or new topic: requires a search
        print(">>> Decision: Web Search (New Topic)")
        return {"next": "web_search"} 

def generate_response(state: AgentState):
    """
    Node: Uses the LLM to process search results/history and generate the final response.
    """
    print("--- Generating Final Response ---")
    
    # Define a detailed prompt for the LLM
    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(
                "You are a helpful Cooking Agent. Your task is to guide the user on how to cook a dish. "
                "You MUST structure your response into three clear sections: "
                "1. Ingredients List, 2. Step-by-Step Cooking Instructions, and 3. Health Benefits. "
                "Use the provided web search results and conversation history to extract all necessary information."
                "If this is a follow-up question, answer it based on the previous context and search results."
            ),
            # Pass the entire conversation history to the LLM for context
            *state['chat_history'],
            
            # Contextual information for the LLM
            HumanMessage(
                content=f"Web Search Results for latest query ({state['query']}):\n{state['search_results']}"
            )
        ]
    )

    # Invoke the LLM with the prompt
    chain = prompt | llm
    
    # FIX: Cast the TypedDict 'state' to a standard Dict to avoid Pylance error
    state_as_dict = cast(Dict[str, Any], state)
    response = chain.invoke(state_as_dict) 
    
    # Add the AI's response to the chat history
    state['chat_history'].append(response)
    
    # Return the updated state
    return {"chat_history": state['chat_history']}