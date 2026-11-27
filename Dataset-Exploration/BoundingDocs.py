import json
import os
import random
from io import BytesIO

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None

OUTPUT_DIR = "Dataset-Exploration/Data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Matches actual 'source' strings in letxbe/BoundingDocs (e.g. 'vrdu-ad-buy-form')
TARGET_SOURCES = ["funsd", "sp-docvqa", "mp-docvqa", "deepform", "vrdu"]


def boundingdocs_to_qwen_box(box):
    """
    Converts BoundingDocs [width, height, x, y] (0-1000 scale, top-left origin)
    to Qwen3.5 [x1, y1, x2, y2] (0-1000 scale, top-left origin).
    """
    w, h, x, y = box
    x1 = int(round(x))
    y1 = int(round(y))
    x2 = int(round(x + w))
    y2 = int(round(y + h))
    return [
        max(0, min(1000, x1)),
        max(0, min(1000, y1)),
        max(0, min(1000, x2)),
        max(0, min(1000, y2)),
    ]


def qwen_box_to_pixels(qwen_box, img_w, img_h):
    x1, y1, x2, y2 = qwen_box
    return [
        int(x1 / 1000.0 * img_w),
        int(y1 / 1000.0 * img_h),
        int(x2 / 1000.0 * img_w),
        int(y2 / 1000.0 * img_h),
    ]


def decode_hf_image(img_entry):
    if isinstance(img_entry, dict):
        if img_entry.get("bytes"):
            return Image.open(BytesIO(img_entry["bytes"])).convert("RGB")
        if img_entry.get("path") and os.path.exists(img_entry["path"]):
            return Image.open(img_entry["path"]).convert("RGB")
    if isinstance(img_entry, Image.Image):
        return img_entry.convert("RGB")
    raise ValueError(f"Unsupported image format: {type(img_entry)}")


def read_single_row(pf, row_idx):
    current_offset = 0
    for rg in range(pf.num_row_groups):
        rg_rows = pf.metadata.row_group(rg).num_rows
        if current_offset <= row_idx < current_offset + rg_rows:
            rg_table = pf.read_row_group(rg)
            local_idx = row_idx - current_offset
            return {col: rg_table[col][local_idx].as_py() for col in rg_table.column_names}
        current_offset += rg_rows
    return None


def main():
    api = HfApi()
    fs = HfFileSystem()

    repo_files = api.list_repo_files("letxbe/BoundingDocs", repo_type="dataset")
    train_shards = sorted([f for f in repo_files if f.startswith("data/train-") and f.endswith(".parquet")])
    print(f"Found {len(train_shards)} train parquet shards. Scanning 'source' column only...")

    shuffled_shards = train_shards.copy()
    random.seed(42)
    random.shuffle(shuffled_shards)

    found_locations = {}  # target -> (shard_path, row_idx)

    for shard in shuffled_shards:
        if len(found_locations) == len(TARGET_SOURCES):
            break

        hf_path = f"datasets/letxbe/BoundingDocs/{shard}"
        try:
            table = pq.read_table(hf_path, columns=["source"], filesystem=fs)
            sources = table["source"].to_pylist()
        except Exception as e:
            print(f"Skipping {shard}: {e}")
            continue

        for target in TARGET_SOURCES:
            if target in found_locations:
                continue
            matching_indices = [i for i, s in enumerate(sources) if s and target in s.lower()]
            if matching_indices:
                chosen_row = random.choice(matching_indices)
                found_locations[target] = (hf_path, chosen_row)
                print(f"  Located {target} ({sources[chosen_row]}) in {shard} at row {chosen_row}")

    summary_records = []

    for idx, src in enumerate(TARGET_SOURCES, start=1):
        if src not in found_locations:
            print(f"[{idx}/5] Could not find {src}")
            continue

        hf_path, row_idx = found_locations[src]
        print(f"[{idx}/5] Fetching row {row_idx} for {src} from {hf_path.split('/')[-1]}...")
        pf = pq.ParquetFile(hf_path, filesystem=fs)
        row_dict = read_single_row(pf, row_idx)

        # Q&A is a JSON string mapping question_id -> {"question": ..., "answers": [...], "rephrased_question": ...}
        raw_qa = row_dict["Q&A"]
        while isinstance(raw_qa, str):
            raw_qa = json.loads(raw_qa)

        qa_entries = list(raw_qa.values()) if isinstance(raw_qa, dict) else raw_qa
        valid_qas = [
            q for q in qa_entries
            if isinstance(q, dict)
            and q.get("answers")
            and any(isinstance(a, dict) and a.get("location") for a in q["answers"])
        ]

        if not valid_qas:
            print(f"  -> No grounded answers in row {row_idx} for {src}")
            continue

        qa = random.choice(valid_qas)
        ans_obj = next(a for a in qa["answers"] if isinstance(a, dict) and a.get("location"))
        page_idx = max(0, int(ans_obj.get("page", 1)) - 1)

        doc_images = row_dict["doc_images"]
        if page_idx >= len(doc_images):
            page_idx = 0

        pil_img = decode_hf_image(doc_images[page_idx])
        img_w, img_h = pil_img.size

        raw_filename = f"{idx:02d}_{src}_raw.png"
        raw_path = os.path.join(OUTPUT_DIR, raw_filename)
        pil_img.save(raw_path)

        vis_img = pil_img.copy()
        draw = ImageDraw.Draw(vis_img)

        # doc_ocr is a list of JSON-encoded strings (one per page)
        word_boxes_qwen = []
        raw_ocr_list = row_dict.get("doc_ocr") or []
        if isinstance(raw_ocr_list, str):
            raw_ocr_list = json.loads(raw_ocr_list)

        if page_idx < len(raw_ocr_list):
            page_ocr = raw_ocr_list[page_idx]
            while isinstance(page_ocr, str):
                page_ocr = json.loads(page_ocr)

            for b in page_ocr.get("Blocks", []):
                if b.get("BlockType") == "WORD":
                    bb = b.get("Geometry", {}).get("BoundingBox", {})
                    if all(k in bb for k in ("Left", "Top", "Width", "Height")):
                        q_wbox = [
                            int(round(bb["Left"] * 1000)),
                            int(round(bb["Top"] * 1000)),
                            int(round((bb["Left"] + bb["Width"]) * 1000)),
                            int(round((bb["Top"] + bb["Height"]) * 1000)),
                        ]
                        draw.rectangle(qwen_box_to_pixels(q_wbox, img_w, img_h), outline="blue", width=1)
                        word_boxes_qwen.append({"text": b.get("Text", ""), "bbox_2d": q_wbox})

        # Draw answer bounding boxes (thick red)
        locations = ans_obj["location"]
        if locations and isinstance(locations[0], (int, float)):
            locations = [locations]

        # Draw answer bounding boxes (thinner red border)
        qwen_answer_boxes = []
        for loc in locations:
            q_box = boundingdocs_to_qwen_box(loc)
            qwen_answer_boxes.append(q_box)
            draw.rectangle(qwen_box_to_pixels(q_box, img_w, img_h), outline="red", width=2)

        vis_filename = f"{idx:02d}_{src}_annotated.png"
        vis_path = os.path.join(OUTPUT_DIR, vis_filename)
        vis_img.save(vis_path)

        question_text = qa.get("rephrased_question") or qa.get("question")
        record = {
            "sample_id": idx,
            "source": row_dict.get("source"),
            "doc_id": row_dict.get("doc_id"),
            "page_index": page_idx,
            "image_size": [img_w, img_h],
            "question": question_text,
            "answer": ans_obj.get("value"),
            "qwen_answer_bbox_0_1000": qwen_answer_boxes,
            "raw_image_file": raw_filename,
            "annotated_image_file": vis_filename,
            "word_ocr_count": len(word_boxes_qwen),
        }
        summary_records.append(record)
        print(f"  Q: {question_text}")
        print(f"  A: {ans_obj.get('value')} | Qwen Box: {qwen_answer_boxes}")
        print(f"  Saved: {vis_path}")

    meta_path = os.path.join(OUTPUT_DIR, "samples_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(summary_records, f, indent=2, ensure_ascii=False)
    print(f"\nDone! Check '{OUTPUT_DIR}/' for raw images, annotated images, and samples_metadata.json.")


if __name__ == "__main__":
    main()