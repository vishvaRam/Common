import asyncio
import base64
import mimetypes
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

VLLM_BASE_URL = "http://203.57.40.210:10003/v1"
VLLM_API_KEY = "EMPTY"
MODEL_ID = "nvidia/Gemma-4-26B-A4B-NVFP4"
MAX_SOFT_TOKENS = 1120  # Gemma 4 valid vision token budgets: 70, 140, 280, 560, 1120

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}

SYSTEM_PROMPT = """You are a verbatim multilingual OCR transcription engine.
Transcribe every visible word, number, symbol, and punctuation mark from the document image into clean Markdown.

Strict Rules:
1. Preserve the EXACT original language(s) and script(s) (e.g., Tamil, Hindi, English, mixed scripts). Do NOT translate, transliterate, summarize, or paraphrase.
2. Preserve exact spelling, capitalization, diacritics, and formatting even if the source contains typos.
3. Maintain the natural reading order and document hierarchy using Markdown headings, lists, and GitHub-flavored Markdown tables for tabular data.
4. Output ONLY the transcribed Markdown content. Do not wrap the response in ```markdown code fences or add commentary."""

USER_PROMPT = "Transcribe all text from this page verbatim into Markdown, preserving the exact words, scripts, and layout."


@dataclass
class PageOCRResult:
    page_num: int
    markdown: str
    prompt_tokens: int
    image_tokens: int
    prompt_text_tokens: int
    completion_tokens: int
    total_tokens: int


def load_input_to_base64_pages(
    input_path: Path, dpi: int = 250
) -> list[tuple[int, str, str]]:
    """
    Load a PDF or single image file and return a list of
    (page_number, mime_type, base64_encoded_data).
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    suffix = input_path.suffix.lower()

    if suffix == ".pdf":
        rendered_pages: list[tuple[int, str, str]] = []
        with pymupdf.open(input_path) as doc:
            for idx, page in enumerate(doc, start=1):
                pix = page.get_pixmap(dpi=dpi, alpha=False)
                png_bytes = pix.tobytes("png")
                b64_str = base64.b64encode(png_bytes).decode("utf-8")
                rendered_pages.append((idx, "image/png", b64_str))
        return rendered_pages

    if suffix in IMAGE_EXTENSIONS:
        mime_type, _ = mimetypes.guess_type(input_path)
        if not mime_type:
            mime_type = "image/png"
        img_bytes = input_path.read_bytes()
        b64_str = base64.b64encode(img_bytes).decode("utf-8")
        return [(1, mime_type, b64_str)]

    raise ValueError(
        f"Unsupported file format '{suffix}'. Expected .pdf or one of {sorted(IMAGE_EXTENSIONS)}."
    )


def strip_markdown_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def extract_token_breakdown(usage: object, fallback_image_tokens: int) -> tuple[int, int, int, int, int]:
    """
    Extract (prompt_tokens, image_tokens, prompt_text_tokens, completion_tokens, total_tokens)
    from vLLM's OpenAI-compatible usage payload.
    """
    if usage is None:
        return 0, 0, 0, 0, 0

    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
    completion_tokens = getattr(usage, "completion_tokens", 0) or 0
    total_tokens = getattr(usage, "total_tokens", prompt_tokens + completion_tokens) or 0

    image_tokens = 0
    details = getattr(usage, "prompt_tokens_details", None)
    if details is not None:
        if isinstance(details, dict):
            image_tokens = details.get("image_tokens") or 0
        else:
            image_tokens = getattr(details, "image_tokens", 0) or 0
            # Check Pydantic extra fields if vLLM attaches image_tokens dynamically
            if not image_tokens and getattr(details, "model_extra", None):
                image_tokens = details.model_extra.get("image_tokens") or 0

    # Fallback if this vLLM build omits prompt_tokens_details.image_tokens
    if image_tokens == 0 and prompt_tokens > fallback_image_tokens:
        image_tokens = fallback_image_tokens

    prompt_text_tokens = max(0, prompt_tokens - image_tokens)
    return prompt_tokens, image_tokens, prompt_text_tokens, completion_tokens, total_tokens


async def ocr_single_page(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    page_num: int,
    mime_type: str,
    b64_image: str,
    model: str,
    max_soft_tokens: int = MAX_SOFT_TOKENS,
) -> PageOCRResult:
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": USER_PROMPT},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{b64_image}"},
                },
            ],
        },
    ]

    async with semaphore:
        response = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.0,
            max_tokens=8192,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
                "mm_processor_kwargs": {"max_soft_tokens": max_soft_tokens},
                "repetition_penalty": 1.05,
            },
        )

    content = response.choices[0].message.content or ""
    p_tok, img_tok, txt_tok, c_tok, tot_tok = extract_token_breakdown(
        response.usage, fallback_image_tokens=max_soft_tokens
    )

    return PageOCRResult(
        page_num=page_num,
        markdown=strip_markdown_fences(content),
        prompt_tokens=p_tok,
        image_tokens=img_tok,
        prompt_text_tokens=txt_tok,
        completion_tokens=c_tok,
        total_tokens=tot_tok,
    )


async def process_document_to_markdown(
    input_path: str | Path,
    output_md_path: str | Path,
    model: str = MODEL_ID,
    dpi: int = 250,
    max_soft_tokens: int = MAX_SOFT_TOKENS,
    max_concurrency: int = 2,
) -> None:
    src_file = Path(input_path)
    out_file = Path(output_md_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    pages = load_input_to_base64_pages(src_file, dpi=dpi)
    source_type = f"PDF ({dpi} DPI)" if src_file.suffix.lower() == ".pdf" else "image"
    print(
        f"Loaded {len(pages)} page(s) from {source_type} '{src_file.name}' "
        f"(max_soft_tokens={max_soft_tokens})."
    )

    client = AsyncOpenAI(
        base_url=VLLM_BASE_URL,
        api_key=VLLM_API_KEY,
    )

    semaphore = asyncio.Semaphore(max_concurrency)
    tasks = [
        ocr_single_page(
            client, semaphore, page_num, mime_type, b64_img, model, max_soft_tokens
        )
        for page_num, mime_type, b64_img in pages
    ]

    results = await asyncio.gather(*tasks)
    results.sort(key=lambda item: item.page_num)

    print("\n--- Token Usage Breakdown ---")
    for res in results:
        total_text_tokens = res.prompt_text_tokens + res.completion_tokens
        print(
            f"Page {res.page_num}: "
            f"Image={res.image_tokens} | "
            f"Prompt Text={res.prompt_text_tokens} | "
            f"Output Text={res.completion_tokens} | "
            f"Total Text={total_text_tokens} | "
            f"Total={res.total_tokens}"
        )

    if len(results) > 1:
        sum_img = sum(r.image_tokens for r in results)
        sum_prompt_txt = sum(r.prompt_text_tokens for r in results)
        sum_out_txt = sum(r.completion_tokens for r in results)
        sum_all_txt = sum_prompt_txt + sum_out_txt
        sum_total = sum(r.total_tokens for r in results)
        print(
            f"ALL PAGES: "
            f"Image={sum_img} | "
            f"Prompt Text={sum_prompt_txt} | "
            f"Output Text={sum_out_txt} | "
            f"Total Text={sum_all_txt} | "
            f"Total={sum_total}"
        )

    if len(results) == 1:
        final_markdown = results[0].markdown + "\n"
    else:
        markdown_sections = [
            f"<!-- Page {res.page_num} -->\n\n{res.markdown}" for res in results
        ]
        final_markdown = "\n\n---\n\n".join(markdown_sections) + "\n"

    out_file.write_text(final_markdown, encoding="utf-8")
    print(f"\nSaved verbatim Markdown OCR output to '{out_file}'.")


if __name__ == "__main__":
    asyncio.run(
        process_document_to_markdown(
            input_path="Data/Tamil.png",
            output_md_path="Multilengual-Test/Output/Tamil-local-Gemma-4-26B-A4B-NVFP4-local.md",
            model=MODEL_ID,
            dpi=250,
            max_soft_tokens=1120,
            max_concurrency=2,
        )
    )

# --- Token Usage Breakdown ---
# Page 1: Image=1120 | Prompt Text=180 | Output Text=194 | Total Text=374 | Total=1494