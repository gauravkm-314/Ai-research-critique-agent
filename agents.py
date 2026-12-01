from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search, scrape_url
from dotenv import load_dotenv

load_dotenv()

groq_llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

#gemini_llm = ChatGoogleGenerativeAI(
#    model="gemini-3.8-flash",
#    temperature=0,
#    max_retries=5,
#)
#
## If primary fails (e.g., 503 or rate limit), automatically falls back to the second
#llm = gemini_llm.with_fallbacks([groq_llm])
llm= groq_llm

#1st agent
def build_search_agent():
  return create_agent(
    model=llm,
    tools=[web_search]
  )

#2nd agent
def build_reader_agent():
  return create_agent(
    model=llm,
    tools=[scrape_url]
  )

#writer chain
writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear, structured, insightful reports."),
    ("human", """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual, and professional.""")
])

writer_chain= writer_prompt | llm | StrOutputParser()

#critic_chain

critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a strict and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it honestly.

Report:
{report}

Provide:
1. Overall Score (out of 10)
2. Strengths (2-3 points)
3. Areas for Improvement (2-3 points)
4. Final Verdict (Approved / Needs Revision)

Keep it concise, clear, and actionable.""")
])

critic_chain= critic_prompt | llm | StrOutputParser()
