import os
import re
from tavily import TavilyClient

# Read Tavily API key from environment
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
if not TAVILY_API_KEY:
    raise RuntimeError(
        "TAVILY_API_KEY is not set. Create a .env file or set the environment variable before running."
    )

# Initialize Tavily client with the env key
client = TavilyClient(TAVILY_API_KEY)

def web_search(query: str) -> str:
    """
    Input: search query string
    Output: text summary of top search result with source URL
    """
    response = client.search(query=query, search_depth="advanced", max_results=1)
    if not response.get("results"):
        return "No results found."

    result = response["results"][0]
    content = result.get("content", "")

    # Clean text
    content = re.sub(r"\n+", " ", content)       # remove extra newlines
    content = re.sub(r"##.*? ", "", content)     # remove markdown noise

    summary_text = content[:300].strip() + "..."  # concise summary
    final_output = f"{summary_text} (Source: {result.get('url', 'unknown')})"

    return final_output
