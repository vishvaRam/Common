import base64
import io
import json

import instructor
from openai import OpenAI
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field, model_validator

raw_client = OpenAI(
    base_url="http://213.173.108.27:15526/v1",
    api_key="EMPTY",
)

client = instructor.from_openai(
    raw_client,
    mode=instructor.Mode.JSON_SCHEMA,
)


# Pure Qwen3.5 native grounding schema: ONLY bbox_2d and label
class GroundedField(BaseModel):
    bbox_2d: list[int] = Field(
        description="Tight bounding box [xmin, ymin, xmax, ymax] normalized to 0-1000 enclosing ONLY the printed value."
    )
    label: str = Field(
        description='Format strictly as "<Field Name>: <Extracted Value>", e.g. "Owner Name: VINOTHINI".'
    )

    @model_validator(mode="after")
    def validate_box(self):
        if len(self.bbox_2d) != 4:
            raise ValueError("bbox_2d must contain 4 integers [xmin, ymin, xmax, ymax].")
        xmin, ymin, xmax, ymax = self.bbox_2d
        if not (0 <= xmin < xmax <= 1000 and 0 <= ymin < ymax <= 1000):
            raise ValueError(f"Invalid coordinates: {self.bbox_2d}")
        if ":" not in self.label:
            raise ValueError('label must be formatted as "<Field Name>: <Extracted Value>".')
        return self


def pil_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")  # Lossless PNG preserves sharp 8px RC text
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def extract_and_mark_rc(
    image_path: str,
    output_path: str,
    model_name: str = "Vishva007/Qwen3.5-9B-W4A16-AutoRound-GPTQ",
):
    orig_img = Image.open(image_path).convert("RGB")
    width, height = orig_img.size
    base64_img = pil_to_base64(orig_img)

    # Matches Qwen3.5's native grounding prompt style
    prompt = """\
Locate the 4 printed field values inside the front Vehicle Registration Certificate card on the top-left of the page:
- Owner Name (printed below `Owner Name`)
- Father's Name (printed below `Son/Wife/Daughter of(In case of Individual Owner)`)
- Date of Regn (printed below `Date of Regn.`)
- Engine No (printed below `Engine/Motor Number`)

Output a JSON list where each entry contains:
- "bbox_2d": tight `[xmin, ymin, xmax, ymax]` coordinates (0-1000 scale) wrapping ONLY the printed value text (not the field header above it).
- "label": formatted strictly as `"Owner Name: <value>"`, `"Father's Name: <value>"`, `"Date of Regn: <value>"`, and `"Engine No: <value>"`.
"""

    detections = client.chat.completions.create(
        model=model_name,
        response_model=list[GroundedField],
        max_retries=3,
        temperature=0.0,
        extra_body={
            "chat_template_kwargs": {
                "enable_thinking": True,
                "thinking_token_budget": 1024 * 4,
            }
        },
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{base64_img}",
                            "detail": "high",  # Prevents downsampling of small RC text
                        },
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    )

    # Parse structured dictionary + draw boxes in one pass
    extracted_data = {}
    draw = ImageDraw.Draw(orig_img)
    colors = {
        "Owner Name": "#00C853",     # Green
        "Father's Name": "#2979FF",  # Blue
        "Date of Regn": "#FF6D00",   # Orange
        "Engine No": "#D500F9",      # Purple
    }

    for det in detections:
        field_name, field_val = [part.strip() for part in det.label.split(":", 1)]
        extracted_data[field_name] = {
            "value": field_val,
            "bbox_2d": det.bbox_2d,
        }

        xmin, ymin, xmax, ymax = det.bbox_2d
        abs_xmin = int((xmin / 1000.0) * width)
        abs_ymin = int((ymin / 1000.0) * height)
        abs_xmax = int((xmax / 1000.0) * width)
        abs_ymax = int((ymax / 1000.0) * height)

        color = colors.get(field_name, "#FF1744")
        draw.rectangle([abs_xmin, abs_ymin, abs_xmax, abs_ymax], outline=color, width=3)

        tag = f"{field_name}: {field_val}"
        text_bbox = draw.textbbox((abs_xmin, abs_ymin), tag)
        text_h = text_bbox[3] - text_bbox[1]
        label_y = max(0, abs_ymin - text_h - 4)

        draw.rectangle(
            [
                abs_xmin,
                label_y,
                abs_xmin + (text_bbox[2] - text_bbox[0]) + 6,
                label_y + text_h + 4,
            ],
            fill=color,
        )
        draw.text((abs_xmin + 3, label_y + 1), tag, fill="white")

    print("Extracted RC Data:")
    print(json.dumps(extracted_data, indent=2))

    orig_img.save(output_path)
    print(f"Annotated RC saved to: {output_path}")


if __name__ == "__main__":
    extract_and_mark_rc(
        image_path="Grounding-Test/RC.jpg",
        output_path="Grounding-Test/RC_annotated.jpg",
        model_name="Vishva007/Qwen3.5-9B-W4A16-AutoRound-GPTQ",
    )