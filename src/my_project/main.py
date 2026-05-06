#!/usr/bin/env python
"""
crewai-langchain-demo/src/crewai-langchain-demo/main.py
==================================
Entry point — run with: crewai run

Flow:
1. CrewAI crew runs  → research + email + data + report
2. LangChain flows   → summarize + extract + RAG + conversation
3. All outputs saved → outputs/ folder (overwritten each run)
"""
import sys
import json
from datetime import datetime
from pathlib import Path
from my_project.crew import MyProject


# ── Output helpers ────────────────────────────────────────────────────────────
OUTPUT_DIR = Path(__file__).parent.parent.parent / "outputs"


def setup_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save(filename: str, content: str):
    path = OUTPUT_DIR / filename
    path.write_text(content, encoding="utf-8")
    print(f"   💾 Saved: outputs/{filename}")


def save_json(filename: str, data: dict):
    path = OUTPUT_DIR / filename
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    print(f"   💾 Saved: outputs/{filename}")


def read_output(filename: str) -> str:
    path = OUTPUT_DIR / filename
    return path.read_text(encoding="utf-8") if path.exists() else ""


# ── Main run ──────────────────────────────────────────────────────────────────
def run():
    setup_output_dir()

    inputs = {
        "topic": "AI LLMs",              # 🔁 change to your research topic
        "notify_phone": "+919876543210",  # 📱 WhatsApp number with country code
        "file_path": "",                  # 📄 optional: path to CSV/PDF/Excel
    }

    print(f"\n{'='*60}")
    print(f"🚀 MyProject — Full Run")
    print(f"   Topic : {inputs['topic']}")
    print(f"   Time  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}\n")

    project = MyProject()
    crew_result = None
    lc_results = {}
    run_status = "failed"

    # ── Phase 1: CrewAI ───────────────────────────────────────────────────────
    print("📋 Phase 1: Running CrewAI Crew...\n")
    try:
        crew_result = project.crew().kickoff(inputs=inputs)
        run_status = "crew_completed"
        print("\n✅ CrewAI crew completed!\n")
    except Exception as e:
        print(f"\n❌ CrewAI crew failed: {e}")
        save_json("run_metadata.json", {
            "topic": inputs["topic"],
            "run_at": datetime.now().isoformat(),
            "status": "crew_failed",
            "error": str(e),
        })
        raise

    # ── Phase 2: LangChain Flows ──────────────────────────────────────────────
    print("🔗 Phase 2: Running LangChain Flows...\n")
    try:
        # Use the research output as input for LangChain flows
        research_text = read_output("research.md") or str(crew_result)

        lc_results = project.run_langchain_flows(
            research_text=research_text,
            topic=inputs["topic"],
            file_path=inputs["file_path"],
        )
        run_status = "completed"
        print("\n✅ LangChain flows completed!\n")

    except Exception as e:
        print(f"\n⚠️  LangChain flows failed (crew output still saved): {e}")
        run_status = "langchain_failed"

    # ── Phase 3: Save all outputs ─────────────────────────────────────────────
    print("💾 Phase 3: Saving all outputs...\n")

    # Save crew final result
    if crew_result:
        save("report.md", str(crew_result))

    # Save LangChain outputs
    if lc_results:
        if lc_results.get("executive_summary"):
            save("executive_summary.md", lc_results["executive_summary"])

        if lc_results.get("bullet_summary"):
            save("bullet_summary.md", lc_results["bullet_summary"])

        if lc_results.get("extracted_markdown"):
            save("extracted_intelligence.md", lc_results["extracted_markdown"])

        if lc_results.get("extracted_data"):
            save_json("extracted_data.json", lc_results["extracted_data"])

        if lc_results.get("rag_qa"):
            rag_md = "# RAG Q&A Results\n\n"
            for qa in lc_results["rag_qa"]:
                rag_md += f"## Q: {qa['question']}\n\n"
                rag_md += f"**A:** {qa['answer']}\n\n"
                if qa.get("sources"):
                    rag_md += f"*Sources: {', '.join(qa['sources'])}*\n\n"
                rag_md += "---\n\n"
            save("rag_qa.md", rag_md)

        if lc_results.get("conversation_history"):
            save_json("conversation_history.json", {
                "topic": inputs["topic"],
                "history": lc_results["conversation_history"],
            })

    # Save run metadata
    save_json("run_metadata.json", {
        "topic": inputs["topic"],
        "run_at": datetime.now().isoformat(),
        "status": run_status,
        "outputs": [
            "report.md",
            "research.md",
            "emails.md",
            "data_analysis.md",
            "executive_summary.md",
            "bullet_summary.md",
            "extracted_intelligence.md",
            "extracted_data.json",
            "rag_qa.md",
            "conversation_history.json",
            "run_metadata.json",
        ]
    })

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"✅ All done! Status: {run_status}")
    print(f"📁 outputs/ folder contains:")
    print(f"   CrewAI outputs:")
    print(f"   ├── report.md           ← final crew report")
    print(f"   ├── research.md         ← researcher output")
    print(f"   ├── emails.md           ← email manager output")
    print(f"   └── data_analysis.md    ← data analyst output")
    print(f"   LangChain outputs:")
    print(f"   ├── executive_summary.md    ← summarization flow")
    print(f"   ├── bullet_summary.md       ← summarization flow")
    print(f"   ├── extracted_intelligence.md ← extraction flow")
    print(f"   ├── extracted_data.json     ← extraction flow")
    print(f"   ├── rag_qa.md               ← RAG flow Q&A")
    print(f"   ├── conversation_history.json ← conversation flow")
    print(f"   └── run_metadata.json       ← run info")
    print(f"{'='*60}\n")

    # ── Interactive conversation mode ─────────────────────────────────────────
    if lc_results.get("conversation_flow"):
        print("💬 Entering interactive conversation mode (type 'quit' to exit)...")
        conv = lc_results["conversation_flow"]
        research_text = read_output("research.md") or str(crew_result)
        while True:
            try:
                user_input = input("\nYou: ").strip()
                if user_input.lower() in ["quit", "exit", "q"]:
                    conv.save_history("outputs/conversation_history.json")
                    print("👋 Conversation saved. Goodbye!")
                    break
                if not user_input:
                    continue
                response = conv.chat(user_input, context=research_text[:2000])
                print(f"\nAssistant: {response}")
            except KeyboardInterrupt:
                conv.save_history("outputs/conversation_history.json")
                print("\n👋 Conversation saved.")
                break


def train():
    inputs = {"topic": "AI LLMs", "notify_phone": "+919876543210", "file_path": ""}
    try:
        MyProject().crew().train(
            n_iterations=int(sys.argv[1]),
            filename=sys.argv[2],
            inputs=inputs,
        )
    except Exception as e:
        raise Exception(f"Training error: {e}")


def replay():
    try:
        MyProject().crew().replay(task_id=sys.argv[1])
    except Exception as e:
        raise Exception(f"Replay error: {e}")


def test():
    inputs = {"topic": "AI LLMs", "notify_phone": "+919876543210", "file_path": ""}
    try:
        MyProject().crew().test(
            n_iterations=int(sys.argv[1]),
            openai_model_name=sys.argv[2],
            inputs=inputs,
        )
    except Exception as e:
        raise Exception(f"Test error: {e}")


if __name__ == "__main__":
    run()
