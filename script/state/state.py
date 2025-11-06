from typing import TypedDict, Annotated
from langgraph.graph.message import AnyMessage, add_messages

# The AgentState holds the conversation history and the search results.
class AgentState(TypedDict):
    """
    The state for the Cooking Agent.
    
    chat_history: Stores all messages (user and agent)
    query: The initial user request
    search_results: The text retrieved from the web search tool
    """
    chat_history: Annotated[list[AnyMessage], add_messages]
    query: str
    search_results: str