import json
import os
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)

MODEL = "openai/gpt-oss-120b" 


def call_llm(prompt: str, system: str = "You are a helpful assistant.") -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content.strip()


def orchestrate(topic: str) -> list[dict]:
    prompt = (
        f"I need a short report on: '{topic}'.\n"
        "Break it into 3 to 5 sections that together cover the topic well. "
        "Choose the sections based on the topic itself.\n\n"
        "Reply with ONLY a JSON list, no extra text, in this format:\n"
        '[{"section": "section title", "instructions": "what this section must cover"}]'
    )
    raw = call_llm(prompt, "You are a planner. You output only valid JSON.")

    raw = raw.replace("```json", "").replace("```", "").strip()

    try:
        subtasks = json.loads(raw)
    except json.JSONDecodeError:
        print("   [orchestrator] bad JSON, using a simple default plan")
        subtasks = [
            {"section": "Overview", "instructions": f"Explain {topic} simply."},
            {"section": "Key Points", "instructions": f"List key points about {topic}."},
        ]
    return subtasks


def worker(topic: str, subtask: dict) -> str:
    prompt = (
        f"Overall report topic: {topic}\n"
        f"Your section: {subtask['section']}\n"
        f"Instructions: {subtask['instructions']}\n\n"
        "Write only this section in about 80 words."
    )
    text = call_llm(prompt, "You are a focused writer who handles one section only.")
    return f"## {subtask['section']}\n{text}"


def synthesize(topic: str, sections: list[str]) -> str:
    combined = "\n\n".join(sections)
    prompt = (
        f"Here are the sections of a report on '{topic}':\n\n{combined}\n\n"
        "Combine them into one smooth report. Keep the section headings, "
        "add a one-paragraph introduction at the start and a short conclusion "
        "at the end. Remove any repetition."
    )
    return call_llm(prompt, "You are an editor.")


def run_orchestrator_workers(topic: str) -> str:
    print(f"Topic: {topic}\n")

    print("Step 1: Orchestrator planning...")
    subtasks = orchestrate(topic)
    for i, s in enumerate(subtasks, 1):
        print(f"   {i}. {s['section']}")

    print(f"\nStep 2: Running {len(subtasks)} workers...")
    with ThreadPoolExecutor() as pool:
        sections = list(pool.map(lambda s: worker(topic, s), subtasks))

    print("\nStep 3: Synthesizing final report...")
    return synthesize(topic, sections)


if __name__ == "__main__":
    report = run_orchestrator_workers("Impact of AI agents on small businesses")
    print("\n===== FINAL REPORT =====\n")
    print(report)