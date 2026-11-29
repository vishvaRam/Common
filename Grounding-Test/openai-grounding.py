import base64
import io
from typing import Literal

import instructor
from openai import OpenAI
from PIL import Image, ImageChops, ImageDraw
from pydantic import BaseModel, Field, model_validator

raw_client = OpenAI(
    base_url="http://213.173.108.27:17199/v1",
    api_key="EMPTY",
)

client = instructor.from_openai(
    raw_client,
    mode=instructor.Mode.JSON_SCHEMA,
)


# Match Gemma 4's native grounding JSON schema: [{"box_2d": [...], "label": "..."}]
class DetectedSignature(BaseModel):
    box_2d: list[int] = Field(
        description="Bounding box [ymin, xmin, ymax, xmax] normalized to 0-1000 scale."
    )
    label: Literal["Manager signature", "Dy Manager signature"]

    @model_validator(mode="after")
    def validate_box(self):
        if len(self.box_2d) != 4:
            raise ValueError("box_2d must contain 4 integers [ymin, xmin, ymax, xmax].")
        ymin, xmin, ymax, xmax = self.box_2d
        if not (0 <= ymin < ymax <= 1000 and 0 <= xmin < xmax <= 1000):
            raise ValueError(f"Invalid coordinates: {self.box_2d}")
        return self


def crop_whitespace(img: Image.Image, padding: int = 10) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Crops white borders around the document and returns (cropped_img, (left, top, right, bottom))."""
    bg = Image.new("RGB", img.size, (255, 255, 255))
    diff = ImageChops.difference(img, bg)
    # Threshold minor JPEG compression noise in white margins
    diff = diff.point(lambda p: 255 if p > 20 else 0)
    bbox = diff.getbbox()
    if not bbox:
        return img, (0, 0, img.width, img.height)

    left = max(0, bbox[0] - padding)
    top = max(0, bbox[1] - padding)
    right = min(img.width, bbox[2] + padding)
    bottom = min(img.height, bbox[3] + padding)
    return img.crop((left, top, right, bottom)), (left, top, right, bottom)


def pil_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def detect_and_draw_signatures(
    image_path: str,
    output_path: str,
    model_name: str = "google/gemma-4-12B-it-qat-w4a16-ct",
):
    orig_img = Image.open(image_path).convert("RGB")

    # 1. Crop out the huge white margins so the VLM sees the voucher at full resolution
    cropped_img, (crop_left, crop_top, crop_right, crop_bottom) = crop_whitespace(orig_img)
    crop_w, crop_h = cropped_img.size
    base64_img = pil_to_base64(cropped_img)

    # 2. Use Gemma 4's exact native grounding prompt phrasing
    prompt = """\
You are a document verification and spatial grounding assistant inspecting an Indian bank voucher.

### Target Area
Look exclusively at the bottom-right authorization section beneath the printed header "कृते इण्डियन ओवरसीज़ बैंक / For Indian Overseas Bank", where two printed designation labels appear side-by-side:
1. Left designation: "उप-प्रबंधक Dy. Manager"
2. Right designation: "प्रबंधक Manager"

### Detection & Exclusion Rules
- **What counts as a signature:** Only an actual handwritten signature, initials, or signed flourish placed directly in the blank space *above* the printed designation label ("Dy. Manager" or "Manager") and *below* the "For Indian Overseas Bank" header line.
- **Strictly IGNORE printed text:** Do NOT include the printed words "Manager", "Dy. Manager", "प्रबंधक", "उप-प्रबंधक", or "For Indian Overseas Bank" inside the bounding box.
- **Strictly IGNORE numeric strings & reference numbers:** Long handwritten digit sequences (such as account numbers, cheque numbers, or voucher numbers like "000797587464" written across the lower-middle area) are NOT signatures, even if their trailing digits extend near the "Dy. Manager" column.
- **Blank space rule:** If the space directly above a designation contains only blank paper or stray digits from an adjacent number string, do NOT output an entry for that designation. If neither signature is present, return an empty list `[]`.

### Output Format
Return a JSON list of detected signatures. Each object must contain:
- `"label"`: Either `"Manager signature"` or `"Dy Manager signature"`.
- `"box_2d"`: Tight bounding box `[ymin, xmin, ymax, xmax]` normalized to a `0-1000` scale enclosing ONLY the handwritten signature strokes (excluding printed labels below it).
"""

    # Note: Passing list[DetectedSignature] to Instructor generates a clean array schema
    detections = client.chat.completions.create(
        model=model_name,
        response_model=list[DetectedSignature],
        max_retries=3,
        temperature=0.0,
        # reasoning_effort="low",
        extra_body={
            "chat_template_kwargs": {
                "enable_thinking": True,
                "thinking_token_budget": 1024*4,
            }
        },
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"},
                    },
                ],
            }
        ],
    )

    print("Detections:", [d.model_dump() for d in detections])

    if not detections:
        print("No signatures detected. Leaving image untouched.")
        return

    # 3. Map normalized crop coordinates back to original image pixels and draw
    draw = ImageDraw.Draw(orig_img)
    colors = {
        "Manager signature": "#00C853",     # Green
        "Dy Manager signature": "#2979FF",  # Blue
    }

    for det in detections:
        ymin, xmin, ymax, xmax = det.box_2d

        # Convert 0-1000 crop coordinates -> crop pixels -> original image pixels
        abs_xmin = crop_left + int((xmin / 1000.0) * crop_w)
        abs_ymin = crop_top + int((ymin / 1000.0) * crop_h)
        abs_xmax = crop_left + int((xmax / 1000.0) * crop_w)
        abs_ymax = crop_top + int((ymax / 1000.0) * crop_h)

        color = colors.get(det.label, "#FF1744")
        draw.rectangle([abs_xmin, abs_ymin, abs_xmax, abs_ymax], outline=color, width=4)

        text_bbox = draw.textbbox((abs_xmin, abs_ymin), det.label)
        text_h = text_bbox[3] - text_bbox[1]
        label_y = max(0, abs_ymin - text_h - 6)

        draw.rectangle(
            [
                abs_xmin,
                label_y,
                abs_xmin + (text_bbox[2] - text_bbox[0]) + 8,
                label_y + text_h + 6,
            ],
            fill=color,
        )
        draw.text((abs_xmin + 4, label_y + 2), det.label, fill="white")

    orig_img.save(output_path)
    print(f"Annotated image saved to: {output_path}")


if __name__ == "__main__":
    detect_and_draw_signatures(
        image_path="Grounding-Test/img1.jpg",
        output_path="Grounding-Test/img1_annotated.jpg",
        model_name="Vishva007/Qwen3.5-9B-W4A16-AutoRound-GPTQ",
    )