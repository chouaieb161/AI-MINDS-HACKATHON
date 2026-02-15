from tavily import TavilyClient
import re

# Initialize Tavily client
client = TavilyClient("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")

def web_search(query: str) -> str:
    """
    Input: search query string
    Output: text summary of top search result with source URL
    """
    response = client.search(query=query, search_depth="advanced", max_results=1)
    if not response["results"]:
        return "No results found."
    
    result = response["results"][0]
    content = result["content"]

    # Clean text
    content = re.sub(r"\n+", " ", content)       # remove extra newlines
    content = re.sub(r"##.*? ", "", content)     # remove markdown noise

    summary_text = content[:300].strip() + "..."  # concise summary
    final_output = f"{summary_text} (Source: {result['url']})"
    
    return final_output
