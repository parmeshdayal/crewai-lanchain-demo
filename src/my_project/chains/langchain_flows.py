"""
crewai-langchain-demo/src/crewai-langchain-demo/chains/langchain_flows.py
====================================================
4 LangChain flows integrated into MyProject:

1. RAGFlow            — question answering over uploaded documents
2. SummarizationFlow  — summarize long research text
3. ConversationFlow   — multi-turn conversation with memory
4. ExtractionFlow     — extract structured data from text
"""

import os
from pathlib import Path
from typing import Optional
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import HumanMessage, AIMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import (
    TextLoader, PyPDFLoader, CSVLoader
)
from langchain_core.documents import Document as LCDocument
from pydantic import BaseModel, Field
from typing import List


# ── Shared LLM (Groq - free) ──────────────────────────────────────────────────
def get_llm(temperature: float = 0.1) -> ChatGroq:
    return ChatGroq(
        model="llama-3.1-8b-instant",
        groq_api_key=os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY"),
        temperature=temperature,
    )


# ══════════════════════════════════════════════════════════════════════════════
# 1. RAG FLOW — Question answering over documents
# ══════════════════════════════════════════════════════════════════════════════

class RAGFlow:
    """
    Load documents (txt/pdf/csv) → chunk → embed → FAISS vector store
    → retrieve relevant chunks → answer question with LLM.

    Uses local FAISS (no server needed — unlike ChromaDB).
    """

    def __init__(self):
        self.llm = get_llm()
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.vector_store = None
        self.retriever = None

    def load_documents(self, file_path: str) -> int:
        """Load a file into the vector store. Returns number of chunks."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = path.suffix.lower()
        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
        elif ext == ".csv":
            loader = CSVLoader(file_path)
        else:
            loader = TextLoader(file_path, encoding="utf-8")

        docs = loader.load()

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )
        chunks = splitter.split_documents(docs)

        # Build FAISS vector store locally
        self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        self.retriever = self.vector_store.as_retriever(
            search_kwargs={"k": 5}
        )
        return len(chunks)

    def load_text(self, text: str, source: str = "inline") -> int:
        """Load raw text string directly into vector store."""
        from langchain_core.documents import Document
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.create_documents([text], metadatas=[{"source": source}])
        self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": 5})
        return len(chunks)

    def ask(self, question: str) -> dict:
        """Answer a question using retrieved document context."""
        if not self.retriever:
            return {"answer": "No documents loaded. Call load_documents() first.", "sources": []}

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a helpful assistant. Answer the question using ONLY "
             "the provided context. If the answer is not in the context, say so.\n\n"
             "Context:\n{context}"),
            ("human", "{input}"),
        ])

        doc_chain = create_stuff_documents_chain(self.llm, prompt)
        rag_chain = create_retrieval_chain(self.retriever, doc_chain)
        result = rag_chain.invoke({"input": question})

        sources = list(set(
            doc.metadata.get("source", "unknown")
            for doc in result.get("context", [])
        ))

        return {
            "question": question,
            "answer": result["answer"],
            "sources": sources,
        }

    def save_index(self, path: str = "outputs/faiss_index"):
        """Save FAISS index to disk for reuse."""
        if self.vector_store:
            self.vector_store.save_local(path)

    def load_index(self, path: str = "outputs/faiss_index"):
        """Load existing FAISS index from disk."""
        self.vector_store = FAISS.load_local(
            path, self.embeddings, allow_dangerous_deserialization=True
        )
        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": 5})


# ══════════════════════════════════════════════════════════════════════════════
# 2. SUMMARIZATION FLOW — Summarize long text
# ══════════════════════════════════════════════════════════════════════════════

class SummarizationFlow:
    """
    Summarize long research text, articles, or documents.
    Supports: short (single pass), detailed (with key points), bullet (bullet points).
    """

    def __init__(self):
        self.llm = get_llm(temperature=0.3)

    def summarize(self, text: str, style: str = "short", topic: str = "") -> str:
        """
        Summarize text.
        style options: 'short' | 'detailed' | 'bullets' | 'executive'
        """
        style_prompts = {
            "short": "Summarize the following text in 2-3 sentences.",
            "detailed": (
                "Write a detailed summary of the following text. "
                "Cover all main points, key facts, and important details."
            ),
            "bullets": (
                "Summarize the following text as bullet points. "
                "Each bullet should be one clear, concise insight."
            ),
            "executive": (
                "Write an executive summary of the following text. "
                "Include: Overview (1 sentence), Key Findings (3 bullets), "
                "Recommendations (2 bullets), and Conclusion (1 sentence)."
            ),
        }

        instruction = style_prompts.get(style, style_prompts["short"])
        topic_hint = f" The topic is: {topic}." if topic else ""

        prompt = ChatPromptTemplate.from_messages([
            ("system", f"{instruction}{topic_hint}"),
            ("human", "{text}"),
        ])

        chain = prompt | self.llm | StrOutputParser()

        # Handle long text by chunking
        if len(text) > 12000:
            text = self._chunk_and_summarize(text)

        return chain.invoke({"text": text})

    def _chunk_and_summarize(self, text: str) -> str:
        """Split long text and summarize each chunk, then summarize summaries."""
        splitter = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=200)
        chunks = splitter.split_text(text)

        prompt = ChatPromptTemplate.from_messages([
            ("system", "Summarize this section briefly in 3-5 sentences."),
            ("human", "{text}"),
        ])
        chain = prompt | self.llm | StrOutputParser()

        chunk_summaries = [chain.invoke({"text": chunk}) for chunk in chunks]
        combined = "\n\n".join(chunk_summaries)

        # Final summary of all chunk summaries
        final_prompt = ChatPromptTemplate.from_messages([
            ("system", "Combine these section summaries into one cohesive summary."),
            ("human", "{text}"),
        ])
        final_chain = final_prompt | self.llm | StrOutputParser()
        return final_chain.invoke({"text": combined})

    def summarize_file(self, file_path: str, style: str = "detailed") -> str:
        """Read a file and summarize its content."""
        path = Path(file_path)
        if not path.exists():
            return f"File not found: {file_path}"
        with open(path, encoding="utf-8") as f:
            text = f.read()
        return self.summarize(text, style=style)


# ══════════════════════════════════════════════════════════════════════════════
# 3. CONVERSATION FLOW — Multi-turn chat with memory
# ══════════════════════════════════════════════════════════════════════════════

class ConversationFlow:
    """
    Multi-turn conversation with sliding window memory.
    Remembers last N exchanges. Can be used as a chat interface
    over your research results.
    """

    def __init__(self, system_prompt: str = None, memory_window: int = 10):
        self.llm = get_llm(temperature=0.7)
        self.chat_history: list = []
        self.memory_window = memory_window
        self.system_prompt = system_prompt or (
            "You are a helpful AI assistant. You have access to research findings "
            "and can answer questions based on provided context. Be concise and accurate."
        )

    def chat(self, message: str, context: str = "") -> str:
        """Send a message and get a response. Maintains conversation history."""

        # Build prompt with optional context injection
        context_block = f"\n\nContext:\n{context}" if context else ""

        prompt = ChatPromptTemplate.from_messages([
            ("system", self.system_prompt + context_block),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
        ])

        chain = prompt | self.llm | StrOutputParser()

        # Keep only last N messages (sliding window)
        windowed_history = self.chat_history[-(self.memory_window * 2):]

        response = chain.invoke({
            "input": message,
            "chat_history": windowed_history,
        })

        # Save to history
        self.chat_history.append(HumanMessage(content=message))
        self.chat_history.append(AIMessage(content=response))

        return response

    def reset(self):
        """Clear conversation history."""
        self.chat_history = []

    def get_history(self) -> list:
        """Return conversation history as list of dicts."""
        result = []
        for msg in self.chat_history:
            if isinstance(msg, HumanMessage):
                result.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                result.append({"role": "assistant", "content": msg.content})
        return result

    def save_history(self, path: str = "outputs/conversation.json"):
        """Save conversation history to file."""
        import json
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.get_history(), f, indent=2)


# ══════════════════════════════════════════════════════════════════════════════
# 4. EXTRACTION FLOW — Extract structured data from text
# ══════════════════════════════════════════════════════════════════════════════

class ResearchExtraction(BaseModel):
    """Structured output for research extraction."""
    key_findings: List[str] = Field(description="List of key findings from the text")
    entities: List[str] = Field(description="Important people, companies, or organizations mentioned")
    dates: List[str] = Field(description="Important dates or time references")
    statistics: List[str] = Field(description="Numbers, percentages, or statistics mentioned")
    action_items: List[str] = Field(description="Recommended actions or next steps")
    sentiment: str = Field(description="Overall sentiment: positive, negative, or neutral")


class ExtractionFlow:
    """
    Extract structured data from unstructured text.
    Returns typed, validated Python objects using LLM with structured output.
    """

    def __init__(self):
        self.llm = get_llm(temperature=0.0)  # deterministic for extraction

    def extract_research(self, text: str) -> ResearchExtraction:
        """Extract structured research data from text."""
        structured_llm = self.llm.with_structured_output(ResearchExtraction)

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Extract structured information from the following research text. "
             "Be thorough and accurate. Extract all relevant items for each field."),
            ("human", "{text}"),
        ])

        chain = prompt | structured_llm
        return chain.invoke({"text": text[:8000]})  # cap to avoid rate limits

    def extract_custom(self, text: str, schema: type) -> BaseModel:
        """Extract using a custom Pydantic schema."""
        structured_llm = self.llm.with_structured_output(schema)
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Extract structured information from the following text accurately."),
            ("human", "{text}"),
        ])
        chain = prompt | structured_llm
        return chain.invoke({"text": text[:8000]})

    def extract_to_dict(self, text: str) -> dict:
        """Extract research data and return as plain dict."""
        result = self.extract_research(text)
        return result.model_dump()

    def extract_to_markdown(self, text: str) -> str:
        """Extract and format as markdown report."""
        data = self.extract_to_dict(text)
        lines = ["## Extracted Intelligence\n"]

        if data.get("key_findings"):
            lines.append("### Key Findings")
            lines.extend(f"- {f}" for f in data["key_findings"])
            lines.append("")

        if data.get("entities"):
            lines.append("### Entities Mentioned")
            lines.extend(f"- {e}" for e in data["entities"])
            lines.append("")

        if data.get("statistics"):
            lines.append("### Statistics & Numbers")
            lines.extend(f"- {s}" for s in data["statistics"])
            lines.append("")

        if data.get("dates"):
            lines.append("### Key Dates")
            lines.extend(f"- {d}" for d in data["dates"])
            lines.append("")

        if data.get("action_items"):
            lines.append("### Action Items")
            lines.extend(f"- {a}" for a in data["action_items"])
            lines.append("")

        if data.get("sentiment"):
            lines.append(f"### Overall Sentiment\n{data['sentiment'].capitalize()}")

        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# CONVENIENCE — single import for crew.py
# ══════════════════════════════════════════════════════════════════════════════

def run_all_flows(research_text: str, topic: str, file_path: str = "") -> dict:
    """
    Run all 4 LangChain flows on the research output.
    Called from crew.py after the CrewAI crew finishes.
    Returns dict with all results.
    """
    results = {}

    # 1. Summarization
    print("\n🔗 LangChain: Running Summarization Flow...")
    summarizer = SummarizationFlow()
    results["executive_summary"] = summarizer.summarize(
        research_text, style="executive", topic=topic
    )
    results["bullet_summary"] = summarizer.summarize(
        research_text, style="bullets", topic=topic
    )

    # 2. Extraction
    print("🔗 LangChain: Running Extraction Flow...")
    extractor = ExtractionFlow()
    results["extracted_data"] = extractor.extract_to_dict(research_text)
    results["extracted_markdown"] = extractor.extract_to_markdown(research_text)

    # 3. RAG — load research into vector store for Q&A
    print("🔗 LangChain: Building RAG index from research...")
    rag = RAGFlow()
    rag.load_text(research_text, source=f"research:{topic}")
    results["rag_qa"] = [
        rag.ask(f"What are the most important developments in {topic}?"),
        rag.ask(f"What are the key challenges in {topic}?"),
        rag.ask(f"What are the future predictions for {topic}?"),
    ]
    rag.save_index("outputs/faiss_index")

    # 4. Conversation — prime with research context
    print("🔗 LangChain: Starting Conversation Flow...")
    conv = ConversationFlow(
        system_prompt=(
            f"You are an expert on {topic}. You have just completed deep research "
            f"on this topic. Answer questions based on the research findings provided."
        )
    )
    # Pre-load context into conversation
    conv.chat(
        f"Here is my research on {topic}. Please acknowledge.",
        context=research_text[:3000]
    )
    results["conversation_flow"] = conv
    results["conversation_history"] = conv.get_history()

    return results
