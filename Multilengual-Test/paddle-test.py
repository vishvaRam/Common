import base64
import io
from pathlib import Path

import pymupdf  # PyMuPDF
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from PIL import Image

# Initialize the client pointing to your vLLM server
client = OpenAI(
    api_key="EMPTY",
    base_url="http://157.157.221.29:59617/v1",  # Update to your server URL/port if remote
    timeout=3600,
)

MODEL_NAME = "PaddlePaddle/PaddleOCR-VL-1.8"

# PaddleOCR-VL trigger prompts (must match exact task prefixes)
TASKS = {
    "ocr": "OCR:",
    "table": "Table Recognition:",
    "formula": "Formula Recognition:",
    "chart": "Chart Recognition:",
}


def pil_to_base64(img: Image.Image) -> str:
    buffer = io.BytesIO()
    img.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def render_page_crops(
    page: pymupdf.Page,
    dpi: int = 300,
    num_strips: int = 1,
    overlap_ratio: float = 0.12,
) -> list[str]:
    """
    Renders a PyMuPDF page at high DPI in lossless PNG.
    - num_strips=1 sends the full page (works well for single-page vouchers/receipts).
    - num_strips=2 or 3 splits dense multi-paragraph pages into overlapping strips
      so PaddleOCR-VL-1.8 (designed for element-level crops) doesn't miss small lines.
    """
    zoom = dpi / 72.0
    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(zoom, zoom),
        colorspace=pymupdf.csRGB,
        alpha=False,
    )
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

    if num_strips <= 1:
        return [pil_to_base64(img)]

    w, h = img.size
    strip_h = int(h / num_strips)
    overlap = int(strip_h * overlap_ratio)

    crops_b64: list[str] = []
    for i in range(num_strips):
        top = max(0, i * strip_h - (overlap if i > 0 else 0))
        bottom = min(h, (i + 1) * strip_h + (overlap if i < num_strips - 1 else 0))
        crop = img.crop((0, top, w, bottom))
        crops_b64.append(pil_to_base64(crop))

    return crops_b64


def recognize_image(
    base64_image: str,
    task: str = "ocr",
    max_tokens: int = 4096,
) -> str:
    """
    Sends a single base64 PNG image to PaddleOCR-VL-1.8 on vLLM using its exact task trigger.
    Note: Do not add system prompts or extra instructions—PaddleOCR-VL expects only the task prefix.
    """
    prompt_text = TASKS.get(task, TASKS["ocr"])

    messages: list[ChatCompletionMessageParam] = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{base64_image}",
                    },
                },
                {
                    "type": "text",
                    "text": prompt_text,
                },
            ],
        }
    ]

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.0,
        top_p=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
    )

    return (response.choices[0].message.content or "").strip()


def process_pdf_with_paddleocr_vl(
    pdf_path: str,
    output_md_path: str,
    dpi: int = 300,
    task: str = "ocr",
    num_strips: int = 1,
) -> None:
    doc = pymupdf.open(pdf_path)
    page_outputs: list[str] = []

    print(f"Processing '{pdf_path}' ({len(doc)} pages) with {MODEL_NAME} at {dpi} DPI...")

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        print(f" -> Extracting page {page_idx + 1}/{len(doc)}...")

        crops_b64 = render_page_crops(page, dpi=dpi, num_strips=num_strips)
        crop_texts = [
            recognize_image(base64_image=b64, task=task)
            for b64 in crops_b64
        ]
        page_text = "\n\n".join(t for t in crop_texts if t)
        page_outputs.append(f"## Page {page_idx + 1}\n\n{page_text}")

    doc.close()

    out_path = Path(output_md_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n\n---\n\n".join(page_outputs), encoding="utf-8")
    print(f"Saved extracted output to '{output_md_path}'")


if __name__ == "__main__":
    process_pdf_with_paddleocr_vl(
        pdf_path="Multilengual-Test/Tamil Voucher.pdf",
        output_md_path="Multilengual-Test/Output/paddle_extracted_output.md",
        dpi=300,
        task="ocr",       # Use "table" if a page is primarily a dense bordered table
        num_strips=1,     # Increase to 2 or 3 if a dense page skips lines without PP-DocLayoutV4
    )