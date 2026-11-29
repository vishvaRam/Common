import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# A harder prompt so the model actually needs the extra reasoning budget
PROMPT = (
    "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
    "Also, if 5 machines take 5 minutes to make 5 widgets, how long would 100 machines "
    "take to make 100 widgets? Solve both and explain why people get them wrong."
)

for effort in ["none", "low", "high"]:
    response = client.chat.completions.create(
        model="tencent/hy4-flash",
        messages=[{"role": "user", "content": PROMPT}],
        # Note: OpenRouter translates top-level `reasoning_effort`, or you can use:
        # extra_body={"reasoning": {"effort": effort}}
        reasoning_effort=effort,
    )

    msg = response.choices[0].message
    usage = response.usage

    # Extract reasoning token count
    details = getattr(usage, "completion_tokens_details", None)
    reasoning_tokens = getattr(details, "reasoning_tokens", 0) if details else 0

    # Extract reasoning text length
    r_details = getattr(msg, "reasoning_details", None) or []
    reasoning_text = "\n".join(
        item.get("text", "")
        for item in r_details
        if item.get("type") == "reasoning.text"
    ).strip()

    print(f"\n{'=' * 15} Effort: {effort.upper()} {'=' * 15}")
    print(f"Reasoning Tokens : {reasoning_tokens}")
    print(f"Total Completion : {usage.completion_tokens}")
    print(f"Reasoning Chars  : {len(reasoning_text)}")
    print(f"Answer Preview   : {msg.content[:120].replace(chr(10), ' ')}...")
