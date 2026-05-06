"""
Example: How to plug the 7 tools into CrewAI agents
"""
from crewai import Agent, Task, Crew, Process
from app.tools.toolkit import (
    GmailSearchTool,
    PostgresQueryTool,
    APICallerTool,
    WebScraperTool,
    SlackNotifyTool,
    WhatsAppNotifyTool,
    FileReaderTool,
    ChromaSearchTool,
)

# ── Example 1: Email + Slack Agent ────────────────────────────────────────────
# Reads emails and sends a Slack summary
email_agent = Agent(
    role="Email Manager",
    goal="Monitor inbox and notify team of important emails",
    backstory="You are an executive assistant who reads emails and alerts the team.",
    tools=[GmailSearchTool(), SlackNotifyTool()],
    llm="groq/llama-3.3-70b-versatile",
    verbose=True,
)

email_task = Task(
    description="Search for emails about 'invoice' or 'payment'. Summarize them and send the summary to #finance on Slack.",
    expected_output="Confirmation that Slack message was sent with email summary.",
    agent=email_agent,
)


# ── Example 2: Research + Knowledge Base Agent ────────────────────────────────
# Scrapes web + searches vector DB + notifies
research_agent = Agent(
    role="Research Analyst",
    goal="Research topics using web and internal knowledge base",
    backstory="You are an expert researcher with access to web scraping and internal documents.",
    tools=[WebScraperTool(), ChromaSearchTool(), APICallerTool()],
    llm="groq/llama-3.3-70b-versatile",
    verbose=True,
)

research_task = Task(
    description="Research 'AI trends 2026'. First search the knowledge base, then scrape https://news.ycombinator.com for recent AI news. Combine both.",
    expected_output="A comprehensive research report combining internal knowledge and web sources.",
    agent=research_agent,
)


# ── Example 3: Data Analyst Agent ─────────────────────────────────────────────
# Reads files + queries DB + sends WhatsApp report
data_agent = Agent(
    role="Data Analyst",
    goal="Analyze data from files and database, send reports via WhatsApp",
    backstory="You are a data analyst who reads spreadsheets, queries databases, and reports findings.",
    tools=[FileReaderTool(), PostgresQueryTool(), WhatsAppNotifyTool()],
    llm="groq/llama-3.3-70b-versatile",
    verbose=True,
)

data_task = Task(
    description=(
        "1. Read the sales data from /data/sales.csv. "
        "2. Query the database: SELECT COUNT(*) FROM jobs WHERE status='completed'. "
        "3. Combine the insights and send a summary WhatsApp to +919876543210."
    ),
    expected_output="WhatsApp confirmation with data summary sent.",
    agent=data_agent,
)


# ── Run all as one crew ───────────────────────────────────────────────────────
if __name__ == "__main__":
    crew = Crew(
        agents=[email_agent, research_agent, data_agent],
        tasks=[email_task, research_task, data_task],
        process=Process.sequential,
        verbose=True,
    )
    result = crew.kickoff()
    print(result)
