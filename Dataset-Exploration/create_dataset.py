import random

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict, Image, Sequence
from huggingface_hub import HfApi, HfFileSystem

REPO_OUT = "Vishva007/BoundingDocs-Hard-10K"  # Change repo name if desired
SEED = 42

# Target document counts per split (note: FUNSD and SP-DocVQA take all available rows)
SPLIT_QUOTAS = {
    "train": {
        "funsd": 500,        # Takes all ~149 available in train
        "sp-docvqa": 500,    # Takes all ~200+ available in train
        "mp-docvqa": 2600,
        "deepform": 3400,
        "vrdu": 1650,        # Matches vrdu-ad-buy-form & vrdu-registration-form
    },
    "val": {
        "funsd": 100,
        "sp-docvqa": 100,
        "mp-docvqa": 300,
        "deepform": 400,
        "vrdu": 200,
    },
    "test": {
        "funsd": 100,
        "sp-docvqa": 100,
        "mp-docvqa": 500,
        "deepform": 600,
        "vrdu": 300,
    },
}


def collect_split_table(api, fs, all_files, split_prefix, quotas, seed=42):
    random.seed(seed)
    shards = sorted([f for f in all_files if f.startswith(f"data/{split_prefix}-") and f.endswith(".parquet")])
    random.shuffle(shards)

    # 1. Lightweight scan of 'source' column across shards to plan exact row indices
    shard_selections = {}  # shard -> sorted list of row indices
    collected_counts = {k: 0 for k in quotas}

    print(f"\n[{split_prefix.upper()}] Scanning {len(shards)} shards for source quotas...")
    for shard in shards:
        if all(collected_counts[k] >= quotas[k] for k in quotas):
            break

        hf_path = f"datasets/letxbe/BoundingDocs/{shard}"
        try:
            src_col = pq.read_table(hf_path, columns=["source"], filesystem=fs)["source"].to_pylist()
        except Exception as e:
            print(f"  Skipping {shard}: {e}")
            continue

        chosen_in_shard = set()
        for row_idx, s in enumerate(src_col):
            if not s:
                continue
            s_low = s.lower()
            for key, max_quota in quotas.items():
                if collected_counts[key] < max_quota and key in s_low:
                    chosen_in_shard.add(row_idx)
                    collected_counts[key] += 1
                    break

        if chosen_in_shard:
            shard_selections[hf_path] = sorted(chosen_in_shard)

    print(f"[{split_prefix.upper()}] Selected document counts: {collected_counts}")

    # 2. Read only the selected rows while preserving exact Arrow schema
    tables = []
    for i, (hf_path, target_indices) in enumerate(shard_selections.items(), start=1):
        print(f"  [{i}/{len(shard_selections)}] Fetching {len(target_indices)} rows from {hf_path.split('/')[-1]}...")
        full_shard_table = pq.read_table(hf_path, filesystem=fs)
        sub_table = full_shard_table.take(pa.array(target_indices))
        tables.append(sub_table)

    combined_table = pa.concat_tables(tables)
    # Shuffle rows deterministically
    perm = list(range(combined_table.num_rows))
    random.shuffle(perm)
    return combined_table.take(pa.array(perm))


def main():
    api = HfApi()
    fs = HfFileSystem()
    all_files = api.list_repo_files("letxbe/BoundingDocs", repo_type="dataset")

    ds_dict = {}
    for split_name, quotas in SPLIT_QUOTAS.items():
        arrow_table = collect_split_table(api, fs, all_files, split_name, quotas, seed=SEED)
        ds = Dataset(arrow_table)
        # Cast doc_images so Hugging Face Hub renders image previews automatically in the Dataset Viewer
        ds = ds.cast_column("doc_images", Sequence(Image()))
        ds_dict[split_name] = ds

    dataset_dict = DatasetDict(ds_dict)
    print("\nFinal DatasetDict summary:")
    print(dataset_dict)

    print(f"\nPushing to Hugging Face Hub: {REPO_OUT} ...")
    dataset_dict.push_to_hub(REPO_OUT, max_shard_size="500MB", private=False)
    print("Upload complete!")


if __name__ == "__main__":
    main()