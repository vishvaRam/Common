import json
import os
from dotenv import load_dotenv
from openai import APIError, BadRequestError, OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

MODEL = "z-ai/glm-5.3-flash"

PROMPT = (
    "Five houses in a row are painted red, green, white, yellow, and blue. "
    "The Brit lives in the red house. The Swede keeps dogs. The Dane drinks tea. "
    "The green house is immediately to the left of the white house. "
    "The green house's owner drinks coffee. The person who plays polo rears birds. "
    "The owner of the yellow house plays hockey. The man in the center house drinks milk. "
    "The Norwegian lives in the first house. The man who plays baseball lives next to the one who keeps cats. "
    "The man who keeps horses lives next to the man who plays hockey. "
    "The owner who plays billiards drinks beer. The German plays soccer. "
    "The Norwegian lives next to the blue house. The man who plays baseball has a neighbor who drinks water. "
    "Who owns the fish? Provide only the nationality and the house number (1 to 5)."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "submit_answer",
            "description": "Submit the final deduction for who owns the fish.",
            "parameters": {
                "type": "object",
                "properties": {
                    "nationality": {"type": "string"},
                    "house_number": {"type": "integer"},
                },
                "required": ["nationality", "house_number"],
            },
        },
    }
]


def test_direct_reasoning_effort(effort: str):
    """Uses OpenAI-style top-level `reasoning_effort` directly on .create()."""
    label = f"DIRECT reasoning_effort='{effort}'"
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": PROMPT}],
            reasoning_effort=effort,
            temperature=0.6,
            max_completion_tokens=4096,
            stop=["### END ###"],
        )
        print_metrics(label, response)
    except BadRequestError as e:
        print(f"\n{'=' * 18} {label} {'=' * 18}")
        print(f"SKIPPED (400 BadRequest): {e.message}")
    except APIError as e:
        print(f"\n{'=' * 18} {label} {'=' * 18}")
        print(f"ERROR ({e.status_code}): {e.message}")


def test_reasoning_map_and_all_params(
    effort: str = "medium",
    exclude: bool = False,
    with_tools: bool = False,
    with_json: bool = False,
):
    """Uses OpenRouter's `reasoning` map plus the full parameter table."""
    label = f"MAP reasoning(effort='{effort}', exclude={exclude}, tools={with_tools}, json={with_json})"
    kwargs = {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0.6,
        "max_tokens": 4096,
        "stop": ["### END ###"],
    }

    if with_tools:
        kwargs["tools"] = TOOLS
        kwargs["tool_choice"] = "auto"

    if with_json:
        kwargs["response_format"] = {"type": "json_object"}
        kwargs["messages"][0]["content"] += ' Return JSON: {"nationality": "...", "house_number": 1}'

    try:
        response = client.chat.completions.create(
            **kwargs,
            extra_body={
                "reasoning": {
                    "effort": effort,
                    "exclude": exclude,
                }
            },
        )
        print_metrics(label, response)
    except BadRequestError as e:
        print(f"\n{'=' * 18} {label} {'=' * 18}")
        print(f"SKIPPED (400 BadRequest): {e.message}")
    except APIError as e:
        print(f"\n{'=' * 18} {label} {'=' * 18}")
        print(f"ERROR ({e.status_code}): {e.message}")


def print_metrics(label: str, response):
    raw = response.model_dump()
    msg = response.choices[0].message
    usage = response.usage

    comp_details = getattr(usage, "completion_tokens_details", None)
    reasoning_tokens = getattr(comp_details, "reasoning_tokens", 0) if comp_details else 0

    r_details = getattr(msg, "reasoning_details", None) or []
    reasoning_text = "\n".join(
        item.get("text", "") for item in r_details if item.get("type") == "reasoning.text"
    ).strip() or (getattr(msg, "reasoning", None) or "")

    print(f"\n{'=' * 18} {label} {'=' * 18}")
    print(f"Provider         : {raw.get('provider', 'N/A')}")
    print(f"Reasoning Tokens : {reasoning_tokens}")
    print(f"Total Completion : {usage.completion_tokens}")
    print(f"Reasoning Chars  : {len(reasoning_text)}")
    print(f"Cost (USD)       : {raw.get('usage', {}).get('cost', 'N/A')}")
    if msg.content:
        print(f"Answer           : {msg.content.strip().replace(chr(10), ' ')}")
    if getattr(msg, "tool_calls", None):
        print(f"Tool Call        : {json.dumps([tc.model_dump()['function'] for tc in msg.tool_calls])}")


if __name__ == "__main__":
    # 1. Test top-level `reasoning_effort` directly ("none" will be caught and skipped)
    for effort in ["none", "low", "medium", "high"]:
        test_direct_reasoning_effort(effort)

    # 2. Test `reasoning` map with `exclude=True`, `tools`, and `response_format`
    test_reasoning_map_and_all_params(effort="medium", exclude=True)
    test_reasoning_map_and_all_params(effort="low", with_tools=True)
    test_reasoning_map_and_all_params(effort="low", with_json=True)