from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task

from my_project.tools.toolkit import (
    gmail_search_tool,
    postgres_query_tool,
    api_caller_tool,
    web_scraper_tool,
    slack_notify_tool,
    whatsapp_notify_tool,
    file_reader_tool,
    chroma_search_tool,
)


@CrewBase
class MyProject:
    """
    MyProject Crew
    ==============
    4 agents × 4 tasks with all 7 tools integrated:
    - Researcher     → web_scraper, chroma_search, api_caller
    - Email Manager  → gmail_search, slack_notify, whatsapp_notify
    - Data Analyst   → postgres_query, file_reader
    - Reporter       → slack_notify (sends final report notification)
    """

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    # ── AGENTS ────────────────────────────────────────────────────────────────

    @agent
    def researcher(self) -> Agent:
        return Agent(
            config=self.agents_config["researcher"],
            tools=[
                web_scraper_tool,      # scrape web pages
                #chroma_search_tool,    # search knowledge base
                #api_caller_tool,       # call external APIs
            ],
            verbose=True,
        )

    @agent
    def email_manager(self) -> Agent:
        return Agent(
            config=self.agents_config["email_manager"],
            tools=[
                gmail_search_tool,     # search Gmail inbox
                slack_notify_tool,     # send Slack messages
                whatsapp_notify_tool,  # send WhatsApp via Twilio
            ],
            verbose=True,
        )

    @agent
    def data_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["data_analyst"],
            tools=[
                postgres_query_tool,   # query Postgres DB
                file_reader_tool,      # read PDF/CSV/Excel
            ],
            verbose=True,
        )

    @agent
    def reporting_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["reporting_analyst"],
            tools=[
                slack_notify_tool,     # notify team when report is ready
            ],
            verbose=True,
        )

    # ── TASKS ─────────────────────────────────────────────────────────────────

    @task
    def research_task(self) -> Task:
        return Task(
            config=self.tasks_config["research_task"],
            agent=self.researcher(),
        )

    @task
    def email_task(self) -> Task:
        return Task(
            config=self.tasks_config["email_task"],
            agent=self.email_manager(),
        )

    @task
    def data_task(self) -> Task:
        return Task(
            config=self.tasks_config["data_task"],
            agent=self.data_analyst(),
        )

    @task
    def reporting_task(self) -> Task:
        return Task(
            config=self.tasks_config["reporting_task"],
            agent=self.reporting_analyst(),
            context=[
                self.research_task(),
                self.email_task(),
                self.data_task(),
            ],
            output_file="report.md",
        )

    # ── CREW ──────────────────────────────────────────────────────────────────

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,  # research → email → data → report
            verbose=True,
        )
