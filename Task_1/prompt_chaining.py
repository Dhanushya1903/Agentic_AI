import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)

MODEL = "openai/gpt-oss-120b"


def call_llm(prompt: str) -> str:
    """One LLM call: prompt in, text out."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


def gate_check_outline(outline: str) -> bool:
    """Programmatic check: outline must have 3-6 numbered points."""
    lines = [l for l in outline.splitlines() if l.strip()[:2].rstrip(".").isdigit()]
    print(f"   [gate] found {len(lines)} numbered sections")
    return 3 <= len(lines) <= 6


def run_chain(topic: str) -> str:
    print("Step 1: Creating outline...")
    outline_prompt = (
        f"Create a short blog outline on the topic: '{topic}'.\n"
        "Rules: 3 to 5 numbered sections, one line each. Output only the outline."
    )
    outline = call_llm(outline_prompt)
    print(outline, "\n")

    if not gate_check_outline(outline):
        print("   [gate] failed, retrying once...")
        outline = call_llm(outline_prompt)
        if not gate_check_outline(outline):
            raise ValueError("Outline failed the gate twice. Stopping the chain.")

    print("\nStep 2: Writing blog post...")
    blog = call_llm(
        "Write a friendly blog post of about 250 words that follows this outline exactly:\n\n"
        f"{outline}"
    )
    print(blog, "\n")

    print("\nStep 3: Translating to Tamil...")
    translated = call_llm(
        "Translate this blog post into natural, simple Tamil. "
        "Keep the same structure. Output only the translation:\n\n"
        f"{blog}"
    )
    return translated


if __name__ == "__main__":
    final = run_chain("Benefits of learning AI agents as a beginner")
    print("\n===== FINAL OUTPUT =====\n")
    print(final)