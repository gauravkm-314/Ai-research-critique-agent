# Multi-Step AI Research & Critique Pipeline

An automated end-to-end research assistant built with **LangChain**, **Google Gemini / Groq**, **Tavily Search**, and **Streamlit**. Given any research topic, the pipeline autonomously searches the web, scrapes top source articles for deeper context, synthesizes a structured research report, and evaluates the output using an automated critic stage.

---

## Architecture & Workflow

The system orchestrates four specialized stages sequentially:

1. **Search Agent (`agents.py`)** – Uses `create_agent` with a custom **Tavily** search tool (`web_search`) to retrieve recent, relevant titles, snippets, and URLs.
2. **Reader Agent (`agents.py`)** – Analyzes the search results, selects the most relevant source URL, and extracts clean article text via **BeautifulSoup** (`scrape_url`).
3. **Writer Chain (`agents.py`)** – Combines search findings and scraped full-text content using **LCEL** (`ChatPromptTemplate | llm | StrOutputParser`) to generate a structured report (Introduction, Key Findings, Conclusion, and Sources).
4. **Critic Chain (`agents.py`)** – Reviews the generated report against quality criteria and outputs an overall score (out of 10), strengths, areas for improvement, and a final verdict (`Approved` / `Needs Revision`).

```text
User Topic
   │
   ▼
[1. Search Agent] ──► Tavily Web Search API
   │
   ▼
[2. Reader Agent] ──► Requests + BeautifulSoup Scraper
   │
   ▼
[3. Writer Chain] ──► Structured Markdown Report (LCEL)
   │
   ▼
[4. Critic Chain] ──► Automated Quality Score & Feedback
```


## Project Structure
```text

research_agent_project/
├── agents.py           # Agent builders (Search, Reader) and LCEL chains (Writer, Critic)
├── pipeline.py         # End-to-end pipeline orchestration and CLI entry point
├── tools.py            # Custom @tool definitions for Tavily search and web scraping
├── app.py              # Streamlit web interface
├── requirements.txt    # Python dependencies
├── .env.example        # Template for required API keys
└── .gitignore          # Excludes .venv, .env, and __pycache__
```


## Quick Start


1. Install dependencies:

```Bash
pip install -r requirements.txt
```


2. Set up environment variables in a .env file:

```.env
GOOGLE_API_KEY=your_gemini_api_key
TAVILY_API_KEY=your_tavily_api_key
GROQ_API_KEY=your_groq_api_key
```


3. Run the app:

```Bash
# Web UI
streamlit run app.py
```