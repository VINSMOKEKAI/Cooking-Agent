from langgraph.graph import StateGraph, END
from script.state.state import AgentState
# FIX: Ensure all function names are correctly imported
from script.graph.nodes import call_tool, generate_response, route_request 

# Define the graph structure
workflow = StateGraph(AgentState)

# 1. Add all nodes with unique names
workflow.add_node("router", route_request)
workflow.add_node("web_search", call_tool)
workflow.add_node("response_generation", generate_response)

# Set the entry point of the graph to the router
workflow.set_entry_point("router")

# --- Define Conditional Edges (The Core Logic) ---

# 2. Path out of the Router
workflow.add_conditional_edges(
    "router",
    lambda x: x['next'],  # LangGraph looks for the value of the 'next' key returned by the router node
    {
        "web_search": "web_search",          # If 'web_search' is returned, go to the web_search node
        "continue_chat": "response_generation" # If 'continue_chat' is returned, go straight to response_generation
    },
)

# 3. Path after a Web Search (always goes to generate response)
workflow.add_edge("web_search", "response_generation")

# 4. Define the end point (The response node is the final step)
workflow.add_edge("response_generation", END)

# Compile the graph
cooking_agent_graph = workflow.compile()

print("--- LangGraph Compiled Successfully ---")