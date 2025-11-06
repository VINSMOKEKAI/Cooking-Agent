from langchain_community.tools import DuckDuckGoSearchRun

# Initialize the DuckDuckGo search tool
# We give it a specific name and description so the LLM knows when to use it.
duckduckgo_search_tool = DuckDuckGoSearchRun(
    name="recipe_and_benefit_search",
    description="A tool to search the web for recipes, ingredients, and health benefits of a specific dish or food. Also tell if the food is healthy or not"
)

# A list of tools for the LangGraph
tools = [duckduckgo_search_tool]