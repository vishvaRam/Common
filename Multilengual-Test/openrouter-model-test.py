import asyncio
import base64
import mimetypes
import os
from pathlib import Path

import pymupdf  # PyMuPDF
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "your-openrouter-api-key")
MODEL_ID = "google/gemma-4-26b-a4b-it"  # or "google/gemma-4-31b-it:free"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}

SYSTEM_PROMPT = """You are a verbatim multilingual OCR transcription engine.
Transcribe every visible word, number, symbol, and punctuation mark from the document image into clean Markdown.

Strict Rules:
1. Preserve the EXACT original language(s) and script(s) (e.g., Tamil, Hindi, English, mixed scripts). Do NOT translate, transliterate, summarize, or paraphrase.
2. Preserve exact spelling, capitalization, diacritics, and formatting even if the source contains typos.
3. Maintain the natural reading order and document hierarchy using Markdown headings, lists, and GitHub-flavored Markdown tables for tabular data.
4. Output ONLY the transcribed Markdown content. Do not wrap the response in ```markdown code fences or add commentary."""

USER_PROMPT = "Transcribe all text from this page verbatim into Markdown, preserving the exact words, scripts, and layout."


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


async def ocr_single_page(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    page_num: int,
    mime_type: str,
    b64_image: str,
    model: str,
) -> tuple[int, str]:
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
                "reasoning": {"effort": "none"},
            },
        )

    content = response.choices[0].message.content or ""
    return page_num, strip_markdown_fences(content)


async def process_document_to_markdown(
    input_path: str | Path,
    output_md_path: str | Path,
    model: str = MODEL_ID,
    dpi: int = 250,
    max_concurrency: int = 4,
) -> None:
    src_file = Path(input_path)
    out_file = Path(output_md_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    pages = load_input_to_base64_pages(src_file, dpi=dpi)
    source_type = f"PDF ({dpi} DPI)" if src_file.suffix.lower() == ".pdf" else "image"
    print(f"Loaded {len(pages)} page(s) from {source_type} '{src_file.name}'.")

    client = AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
        default_headers={
            "HTTP-Referer": "https://localhost",
            "X-Title": "PyMuPDF-OpenRouter-OCR",
        },
    )

    semaphore = asyncio.Semaphore(max_concurrency)
    tasks = [
        ocr_single_page(client, semaphore, page_num, mime_type, b64_img, model)
        for page_num, mime_type, b64_img in pages
    ]

    results = await asyncio.gather(*tasks)
    results.sort(key=lambda item: item[0])

    if len(results) == 1:
        final_markdown = results[0][1] + "\n"
    else:
        markdown_sections = [
            f"<!-- Page {page_num} -->\n\n{md_text}" for page_num, md_text in results
        ]
        final_markdown = "\n\n---\n\n".join(markdown_sections) + "\n"

    out_file.write_text(final_markdown, encoding="utf-8")
    print(f"Saved verbatim Markdown OCR output to '{out_file}'.")


if __name__ == "__main__":
    # Works with either a PDF ("input.pdf") or an image ("scan.png", "doc.jpg", etc.)
    asyncio.run(
        process_document_to_markdown(
            input_path="Data/Tamil.png",
            output_md_path="Multilengual-Test/Output/tamil-voucher-gemma-4-26b-a4b-it.md",
            model=MODEL_ID,
            dpi=250,
            max_concurrency=4,
        )
    )