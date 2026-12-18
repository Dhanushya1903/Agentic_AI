import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)

MODEL = "openai/gpt-oss-120b" 


def call_llm(prompt: str, system: str = "You are a helpful assistant.") -> str:
    """One LLM call with an optional system prompt."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content.strip()


VALID_ROUTES = ["general", "refund", "technical"]


def classify(query: str) -> str:
    prompt = (
        "Classify the customer query into exactly one category:\n"
        "- general: product info, pricing, shipping, account questions\n"
        "- refund: wants money back, cancellation, return, billing dispute\n"
        "- technical: bug, error, app not working, setup problem\n\n"
        f"Query: {query}\n\n"
        "Reply with ONLY one word: general, refund, or technical."
    )
    label = call_llm(prompt).lower().strip(" .\n")

    if label not in VALID_ROUTES:
        print(f"   [router] unexpected label '{label}', falling back to 'general'")
        label = "general"
    return label


def handle_general(query: str) -> str:
    system = (
        "You are a friendly support agent. Answer product, pricing and shipping "
        "questions briefly and clearly. If you don't know, say so politely."
    )
    return call_llm(query, system)


def handle_refund(query: str) -> str:
    system = (
        "You are a refund specialist. Be empathetic first. Then explain the steps: "
        "1) ask for the order ID, 2) confirm the reason, 3) say refunds take 5-7 "
        "business days. Never promise a refund before the order is verified."
    )
    return call_llm(query, system)


def handle_technical(query: str) -> str:
    system = (
        "You are a technical support engineer. Give numbered troubleshooting steps, "
        "simplest fix first. End by asking for the error message or device details "
        "if the problem continues."
    )
    return call_llm(query, system)

ROUTES = {
    "general": handle_general,
    "refund": handle_refund,
    "technical": handle_technical,
}

def run_router(query: str) -> str:
    print(f"\nQuery: {query}")
    route = classify(query)
    print(f"   [router] -> {route}")
    return ROUTES[route](query)


if __name__ == "__main__":
    test_queries = [
        "Do you ship to Chennai and how long does it take?",
        "I want my money back, the product arrived damaged.",
        "The app crashes every time I open the settings page.",
    ]
    for q in test_queries:
        answer = run_router(q)
        print(f"Answer:\n{answer}\n" + "-" * 60)