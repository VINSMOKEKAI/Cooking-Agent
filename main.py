import os
from dotenv import load_dotenv
from typing import cast # <-- Added for type casting
from script.graph.graph import cooking_agent_graph
from script.state.state import AgentState # <-- Added to use the correct type
from langchain_core.messages import HumanMessage

# Load environment variables (if you had external API keys or configuration)
load_dotenv()

def run_agent(query: str):
    """
    Runs the compiled LangGraph with a user query.
    """
    print(f"\n--- 🍽️ Cooking Agent Activated for: {query} 🍽️ ---\n")

    # 1. Define the input dictionary (the raw data)
    raw_state_input = {
        "query": query,
        "chat_history": [HumanMessage(content=query)],
        "search_results": ""
    }
    
    # 2. Explicitly cast the dictionary to the required AgentState type.
    # This resolves the type-hinting error from the IDE/type checker.
    initial_state = cast(AgentState, raw_state_input)
    
    # 3. Invoke the graph. The result will be the state at the END node.
    # Note: LangGraph returns the final state dictionary.
    final_state = cooking_agent_graph.invoke(initial_state)
    
    # 4. Extract the final message from the chat history
    # The last element of chat_history is the final AI response.
    final_message = final_state["chat_history"][-1].content
    
    print("\n" + "="*50)
    print("✨ AGENT'S FINAL GUIDANCE:")
    print("="*50)
    print(final_message)
    print("="*50 + "\n")


if __name__ == "__main__":
    # Ensure your **Ollama server is running** (e.g., 'ollama serve' in a terminal)
    # and the model is pulled (e.g., 'ollama pull llama3').
    
    user_query = "how to cook a Curry Rice, what are the ingredients, and why is it good for me"
    
    try:
        run_agent(user_query)
    except Exception as e:
        print(f"\n❌ An error occurred during agent execution. Check if your Ollama server is running and the model is loaded.")
        print(f"Details: {e}")