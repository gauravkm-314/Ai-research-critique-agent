from langchain.tools import tool
import requests
from bs4 import BeautifulSoup 
import os
from tavily import TavilyClient
from dotenv import load_dotenv
load_dotenv()
from rich import print

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query: str) -> str:
    """
    Perform a web search using Tavily and return recent and reliable information on a topic. Return the Titles, URLs, and Snippets of the top 5 results. If no results are found, return "No results found."
    """
    results = tavily.search(query=query, max_results=5)

    out=[]
    for r in results['results']:
      out.append(
          f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}\n"
      )
    return "\n-----\n".join(out)

@tool
def scrape_url(url: str) -> str:
   """Scrape and return clean text content from a given URL for deeper reading."""

   try:
        resp= requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        soup= BeautifulSoup(resp.text,"html.parser")
        for tag in soup(["script","style","nav","footer"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)[:3000]

   except Exception as e:
        return f"Could not scrape URL: {str(e)}"
   
#print(scrape_url.invoke("https://www.cricbuzz.com/cricket-news/141103/important-to-give-them-confidence-jurel-on-batting-with-the-tail"))
#print(web_search.invoke("What is the recent news of war?"))