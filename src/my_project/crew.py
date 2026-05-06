from crewai import Agent, Crew, Process, Task
import time
from litellm.exceptions import RateLimitError
from crewai.project import CrewBase, agent, crew, task

from my_project.tools.toolkit import (
    gmail_search_tool,
    postgres_query_tool,
    api_caller_tool,
    web_scraper_tool,
    slack_notify_tool,
    whatsapp_notify_tool,
    file_reader_tool,
    # chroma_search_tool,  # ← enable only when ChromaDB server is running
)

# ── LangChain flows ───────────────────────────────────────────────────────────
from my_project.chains.langchain_flows import (
    RAGFlow,
    SummarizationFlow,
    ConversationFlow,
    ExtractionFlow,
    run_all_flows,
)


@CrewBase
class MyProject:
    """
    MyProject Crew
    ==============
    4 CrewAI agents × 4 tasks + 4 LangChain flows:

    CrewAI Agents:
    - Researcher     → web_scraper, api_caller
    - Email Manager  → gmail_search, slack_notify, whatsapp_notify
    - Data Analyst   → postgres_query, file_reader
    - Reporter       → slack_notify

    LangChain Flows (run after crew finishes):
    - RAGFlow            → Q&A over research output
    - SummarizationFlow  → executive + bullet summaries
    - ConversationFlow   → interactive chat over results
    - ExtractionFlow     → structured data extraction
    """

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    # ── AGENTS ────────────────────────────────────────────────────────────────

    @agent
    def researcher(self) -> Agent:
        return Agent(
            config=self.agents_config["researcher"],
            tools=[
                web_scraper_tool,
                api_caller_tool,
            ],
            verbose=True,
        )

    @agent
    def email_manager(self) -> Agent:
        return Agent(
            config=self.agents_config["email_manager"],
            tools=[
                gmail_search_tool,
                slack_notify_tool,
                whatsapp_notify_tool,
            ],
            verbose=True,
        )

    @agent
    def data_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["data_analyst"],
            tools=[
                postgres_query_tool,
                file_reader_tool,
            ],
            verbose=True,
        )

    @agent
    def reporting_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["reporting_analyst"],
            tools=[
                slack_notify_tool,
            ],
            verbose=True,
        )

    # ── TASKS ─────────────────────────────────────────────────────────────────

    @task
    def research_task(self) -> Task:
        return Task(
            config=self.tasks_config["research_task"],
            agent=self.researcher(),
            output_file="outputs/research.md",
        )

    @task
    def email_task(self) -> Task:
        return Task(
            config=self.tasks_config["email_task"],
            agent=self.email_manager(),
            output_file="outputs/emails.md",
        )

    @task
    def data_task(self) -> Task:
        return Task(
            config=self.tasks_config["data_task"],
            agent=self.data_analyst(),
            output_file="outputs/data_analysis.md",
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
            output_file="outputs/report.md",
        )

    # ── CREW ──────────────────────────────────────────────────────────────────

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
            max_rpm=3,
        )

    # ── LANGCHAIN FLOWS ───────────────────────────────────────────────────────
    # Called from main.py after crew.kickoff() completes

    def run_langchain_flows(self, research_text: str, topic: str, file_path: str = "") -> dict:
        """
        Run all 4 LangChain flows on the CrewAI research output.
        Returns dict with summaries, extracted data, RAG answers, conversation.
        """
        return run_all_flows(research_text, topic, file_path)

    def get_rag(self) -> RAGFlow:
        """Get a standalone RAG instance for interactive Q&A."""
        return RAGFlow()

    def get_conversation(self, topic: str = "") -> ConversationFlow:
        """Get a standalone conversation instance."""
        return ConversationFlow(
            system_prompt=(
                f"You are an expert assistant on {topic}. "
                "Answer questions clearly and concisely based on provided context."
            )
        )

    def get_summarizer(self) -> SummarizationFlow:
        """Get a standalone summarization instance."""
        return SummarizationFlow()

    def get_extractor(self) -> ExtractionFlow:
        """Get a standalone extraction instance."""
        return ExtractionFlow()
