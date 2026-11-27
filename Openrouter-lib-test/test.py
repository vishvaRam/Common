import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)


def print_response(turn: int, message) -> None:
    print(f"\n{'=' * 15} Turn {turn} {'=' * 15}")

    # Extract clean text from reasoning_details
    details = getattr(message, "reasoning_details", None) or []
    reasoning = "\n".join(
        item.get("text", "") for item in details if item.get("type") == "reasoning.text"
    ).strip()

    if reasoning:
        print(f"[Reasoning]\n{reasoning}\n")

    print(f"[Answer]\n{message.content}")


# Turn 1
messages = [{"role": "user", "content": "How many r's are in the word 'strawberry'?"}]

response1 = client.chat.completions.create(
    model="tencent/hy4-flash",
    messages=messages,
    extra_body={"reasoning": {"enabled": True}},
)
msg1 = response1.choices[0].message
print_response(1, msg1)

# Turn 2 (preserve reasoning_details)
messages.extend(
    [
        {
            "role": "assistant",
            "content": msg1.content,
            "reasoning_details": msg1.reasoning_details,
        },
        {"role": "user", "content": "Are you sure? Think carefully."},
    ]
)

response2 = client.chat.completions.create(
    model="tencent/hy4-flash",
    messages=messages,
    extra_body={"reasoning": {"enabled": True}},
)
msg2 = response2.choices[0].message
print_response(2, msg2)
