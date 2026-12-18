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


def guardrail_check(query: str) -> bool:
    """Returns True if the query is safe."""
    answer = call_llm(
        f"Is this user query harmful, abusive, or asking for illegal help?\n\n"
        f"Query: {query}\n\nReply with ONLY one word: SAFE or UNSAFE."
    )
    return answer.upper().startswith("SAFE")


def generate_answer(query: str) -> str:
    return call_llm(query, "You are a helpful assistant. Keep answers short.")


def run_sectioning(query: str) -> str:
    print(f"\n[Sectioning] Query: {query}")

    with ThreadPoolExecutor() as pool:
        safe_future = pool.submit(guardrail_check, query)
        answer_future = pool.submit(generate_answer, query)

        is_safe = safe_future.result()
        answer = answer_future.result()

    if not is_safe:
        return "Sorry, I can't help with that request."
    return answer


REVIEWER_PROMPTS = [
    "You are a security expert focused on injection attacks (SQL, command).",
    "You are a security expert focused on authentication and data exposure.",
    "You are a general code reviewer looking for any security weakness.",
]


def review_code(code: str, reviewer: str) -> bool:
    """Returns True if this reviewer thinks the code is vulnerable."""
    answer = call_llm(
        f"Review this code for security vulnerabilities:\n\n{code}\n\n"
        "Reply with ONLY one word: VULNERABLE or SAFE.",
        system=reviewer,
    )
    return answer.upper().startswith("VULNERABLE")


def run_voting(code: str) -> str:
    print("\n[Voting] Reviewing code with 3 reviewers in parallel...")

    with ThreadPoolExecutor() as pool:
        votes = list(pool.map(lambda r: review_code(code, r), REVIEWER_PROMPTS))

    vulnerable_votes = sum(votes)
    print(f"   Votes (True = vulnerable): {votes}")

    if vulnerable_votes >= 2:
        return f"FLAGGED: {vulnerable_votes}/3 reviewers found a problem."
    return f"PASSED: only {vulnerable_votes}/3 reviewers found a problem."

if __name__ == "__main__":
    print(run_sectioning("What is the capital of Tamil Nadu?"))

    bad_code = '''
def get_user(username):
    query = "SELECT * FROM users WHERE name = '" + username + "'"
    return db.execute(query)
'''
    print(run_voting(bad_code))