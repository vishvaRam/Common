import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="http://213.173.105.23:30005/v1",
    api_key=os.getenv("OPENROUTER_API_KEY") or "EMPTY",
)


def print_response(turn: int, message) -> str:
    print(f"\n{'=' * 15} Turn {turn} {'=' * 15}")

    reasoning = (getattr(message, "reasoning", None) or "").strip()
    answer = (message.content or "").strip()

    if reasoning:
        print(f"[Reasoning]\n{reasoning}\n")

    print(f"[Answer]\n{answer}")
    return answer


# Turn 1
messages = [{"role": "user", "content": "How many r's are in the word 'strawberry'?"}]

response1 = client.chat.completions.create(
    model="Vishva007/Qwen3.5-9B-W4A16-AutoRound-GPTQ",
    messages=messages,
)
answer1 = print_response(1, response1.choices[0].message)

# Turn 2
messages.extend(
    [
        {"role": "assistant", "content": answer1},
        {"role": "user", "content": "Are you sure? Think carefully."},
    ]
)

response2 = client.chat.completions.create(
    model="Vishva007/Qwen3.5-9B-W4A16-AutoRound-GPTQ",
    messages=messages,
)
print_response(2, response2.choices[0].message)
