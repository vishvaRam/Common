import base64
import io
from pathlib import Path

import pymupdf  # PyMuPDF
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from PIL import Image

client = OpenAI(
    base_url="http://81.27.69.178:31612/v1",
    api_key="EMPTY",
)

# Note: If you switch to BF16/FP8 on the server, update this model ID
MODEL_NAME = "Vishva007/Qwen3.5-9B-W4A16-AutoRound-GPTQ"


def pdf_page_to_base64(
    page: pymupdf.Page,
    dpi: int = 300,
    max_dimension: int = 2800,
) -> str:
    """
    Renders a PyMuPDF page at 300 DPI in lossless PNG.
    2800px max dimension keeps total pixels (~5.5M) comfortably inside
    Qwen3VLProcessor's longest_edge=8785920 limit without downscaling blur.
    """
    zoom = dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, colorspace=pymupdf.csRGB, alpha=False)

    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

    if max(img.size) > max_dimension:
        scale = max_dimension / max(img.size)
        new_size = (int(img.width * scale), int(img.height * scale))
        img = img.resize(new_size, Image.Resampling.LANCZOS)

    buffer = io.BytesIO()
    img.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def extract_embedded_text_blocks(page: pymupdf.Page) -> str:
    """
    Extracts embedded digital text blocks sorted in reading order (top-to-bottom, left-to-right).
    Returns empty string if the page is a pure scan/image without embedded text.
    """
    blocks = page.get_text("blocks")
    # Filter text blocks (block_type == 0) and sort by y0, then x0
    text_blocks = [b for b in blocks if b[6] == 0 and b[4].strip()]
    text_blocks.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))

    lines = [b[4].strip().replace("\n", " ") for b in text_blocks]
    return "\n".join(lines)


def extract_multilingual_page(
    image_b64: str,
    embedded_text: str = "",
    target_languages: str = "Tamil, Hindi, and English",
    enable_thinking: bool = False,
) -> str:
    """
    Extracts structured Markdown from a page image using greedy decoding (temperature=0.0)
    and zero presence_penalty so Indic vowel signs (matras/pulli) are never suppressed.
    """
    system_prompt = (
        "You are a high-precision multilingual document OCR and layout reconstruction engine.\n"
        "### Script & Language Rules\n"
        f"- Preserve all original text verbatim in {target_languages}.\n"
        "- Do NOT translate, transliterate, summarize, or substitute native script words.\n"
        "- Copy every Tamil/Hindi consonant, vowel sign (மாத்திரை / உயிர்மெய்), and pulli (்) character-for-character.\n"
        "- Format key-value fields and tables using clean Markdown."
    )

    if embedded_text:
        user_prompt = (
            "Reconstruct this document page into clean, structured Markdown using the image for layout, "
            "tables, and visual alignment, and the extracted PDF text layer below as ground-truth spelling "
            "(fix obvious Latin OCR typos like 'Chennal' -> 'Chennai' only if visually clear on the image, "
            "but keep all Tamil/Hindi characters exact):\n\n"
            f"### Embedded PDF Text Layer\n```\n{embedded_text}\n```"
        )
    else:
        user_prompt = (
            "Transcribe all visible text, tables, and structured fields from this document page "
            "accurately in their original script(s)."
        )

    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{image_b64}",
                    },
                },
                {"type": "text", "text": user_prompt},
            ],
        },
    ]

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        max_tokens=4096,
        # Greedy decoding (0.0) prevents 4-bit quantized models from sampling wrong Indic tokens
        temperature=0.6 if enable_thinking else 0.0,
        top_p=0.95 if enable_thinking else 1.0,
        # CRITICAL: Must be 0.0 for Tamil/Hindi! High presence_penalty suppresses repeated vowel signs (ா, ி, ு, ்)
        presence_penalty=0.0,
        frequency_penalty=0.0,
        extra_body={
            "top_k": 20 if enable_thinking else 1,
            "repetition_penalty": 1.05,  # Slight repetition guard without penalizing recurring vowel signs
            "chat_template_kwargs": {
                "enable_thinking": enable_thinking,
            },
        },
    )

    return response.choices[0].message.content or ""


def process_pdf(
    pdf_path: str,
    output_md_path: str,
    dpi: int = 300,
    use_hybrid_text_layer: bool = True,
    enable_thinking: bool = False,
) -> None:
    doc = pymupdf.open(pdf_path)
    results: list[str] = []

    print(f"Processing '{pdf_path}' ({len(doc)} pages) at {dpi} DPI...")

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        embedded_text = extract_embedded_text_blocks(page) if use_hybrid_text_layer else ""
        mode = "Hybrid (Vision + Text Layer)" if embedded_text else "Pure Vision OCR"
        print(f" -> Page {page_idx + 1}/{len(doc)} [{mode}]...")

        img_b64 = pdf_page_to_base64(page, dpi=dpi)
        page_text = extract_multilingual_page(
            image_b64=img_b64,
            embedded_text=embedded_text,
            enable_thinking=enable_thinking,
        )
        results.append(f"## Page {page_idx + 1}\n\n{page_text}")

    doc.close()

    out_path = Path(output_md_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n\n---\n\n".join(results), encoding="utf-8")
    print(f"Saved extracted output to '{output_md_path}'")


if __name__ == "__main__":
    process_pdf(
        pdf_path="Multilengual-Test/Tamil Voucher.pdf",
        output_md_path="Multilengual-Test/Output/extracted_output.md",
        dpi=300,
        use_hybrid_text_layer=True,  # Automatically falls back to pure OCR on scanned PDFs
        enable_thinking=False,
    )