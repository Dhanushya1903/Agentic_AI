import json
import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)

MODEL = "openai/gpt-oss-120b"  

PASS_SCORE = 8     
MAX_ROUNDS = 3     

CRITERIA = (
    "1. Under 60 words\n"
    "2. Mentions at least one clear benefit for the customer\n"
    "3. Friendly, not pushy tone\n"
    "4. Ends with a short call to action"
)


def call_llm(prompt: str, system: str = "You are a helpful assistant.") -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content.strip()



def generate(product: str, previous_draft: str = "", feedback: str = "") -> str:
    if not feedback:
        prompt = (
            f"Write a product description for: {product}\n\n"
            f"Follow these criteria:\n{CRITERIA}\n\n"
            "Output only the description."
        )
    else:
        prompt = (
            f"Product: {product}\n\n"
            f"Previous draft:\n{previous_draft}\n\n"
            f"Feedback from the reviewer:\n{feedback}\n\n"
            f"Rewrite the draft to fix the feedback. Criteria:\n{CRITERIA}\n\n"
            "Output only the improved description."
        )
    return call_llm(prompt, "You are a skilled marketing copywriter.")


def evaluate(draft: str) -> dict:
    prompt = (
        f"Evaluate this product description:\n\n{draft}\n\n"
        f"Criteria:\n{CRITERIA}\n\n"
        "Reply with ONLY JSON in this format:\n"
        '{"score": <number 1-10>, "feedback": "specific things to improve"}'
    )
    raw = call_llm(prompt, "You are a strict reviewer. You output only valid JSON.")
    raw = raw.replace("```json", "").replace("```", "").strip()

    try:
        result = json.loads(raw)
        return {"score": int(result["score"]), "feedback": result["feedback"]}
    except (json.JSONDecodeError, KeyError, ValueError):
        print("   [evaluator] bad JSON, using generic feedback")
        return {"score": 0, "feedback": "Improve clarity and follow all criteria."}


def run_evaluator_optimizer(product: str) -> str:
    print(f"Product: {product}\n")

    draft = generate(product)
    best_draft = draft

    for round_num in range(1, MAX_ROUNDS + 1):
        print(f"--- Round {round_num} ---")
        print(f"Draft: {draft}")

        result = evaluate(draft)
        print(f"Score: {result['score']}/10")
        print(f"Feedback: {result['feedback']}\n")

        best_draft = draft

        if result["score"] >= PASS_SCORE:
            print("Passed the quality bar. Stopping.")
            return draft

        if round_num == MAX_ROUNDS:
            print("Reached max rounds. Returning the latest draft.")
            break

        draft = generate(product, draft, result["feedback"])

    return best_draft


if __name__ == "__main__":
    final = run_evaluator_optimizer("A reusable stainless steel water bottle")
    print("\n===== FINAL DESCRIPTION =====\n")
    print(final)