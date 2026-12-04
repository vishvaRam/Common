import tempfile
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import EntryNotFoundError

NAMESPACE = "OpenTensorLab"
OLD_HANDLE = "Vishva007"
NEW_HANDLE = "OpenTensorLab"

# Set DRY_RUN = True first to preview changes without pushing
DRY_RUN = False

# Include datasets/spaces too if desired, or keep only ("model",)
REPO_TYPES: tuple[str, ...] = ("dataset",)


def update_readmes(
    namespace: str = NAMESPACE,
    old_handle: str = OLD_HANDLE,
    new_handle: str = NEW_HANDLE,
    repo_types: tuple[str, ...] = REPO_TYPES,
    dry_run: bool = DRY_RUN,
) -> None:
    api = HfApi()

    for repo_type in repo_types:
        if repo_type == "model":
            repos = api.list_models(author=namespace)
        elif repo_type == "dataset":
            repos = api.list_datasets(author=namespace)
        elif repo_type == "space":
            repos = api.list_spaces(author=namespace)
        else:
            raise ValueError(f"Unsupported repo_type: {repo_type}")

        repo_ids = [repo.id for repo in repos]
        print(f"[{repo_type}] Found {len(repo_ids)} repositories under {namespace}\n")

        for repo_id in repo_ids:
            with tempfile.TemporaryDirectory() as tmp_dir:
                try:
                    # Downloads ONLY README.md into an isolated temp directory
                    local_readme = hf_hub_download(
                        repo_id=repo_id,
                        filename="README.md",
                        repo_type=repo_type,
                        local_dir=tmp_dir,
                    )
                except EntryNotFoundError:
                    print(f"SKIP  {repo_id} (no README.md)")
                    continue
                except Exception as exc:
                    print(f"ERROR {repo_id} (download failed): {exc}")
                    continue

                readme_path = Path(local_readme)
                original_text = readme_path.read_text(encoding="utf-8")

                # Case-insensitive replacement handles both Vishva007 and vishva007
                updated_text = original_text.replace(old_handle, new_handle).replace(
                    old_handle.lower(), new_handle
                )

                if updated_text == original_text:
                    print(f"OK    {repo_id} (no '{old_handle}' references found)")
                    continue

                occurrences = original_text.lower().count(old_handle.lower())

                if dry_run:
                    print(
                        f"DRY   {repo_id} (would replace {occurrences} occurrence(s))"
                    )
                    continue

                readme_path.write_text(updated_text, encoding="utf-8")

                try:
                    api.upload_file(
                        path_or_fileobj=str(readme_path),
                        path_in_repo="README.md",
                        repo_id=repo_id,
                        repo_type=repo_type,
                        commit_message=f"Update namespace references from {old_handle} to {new_handle}",
                    )
                    print(f"PUSH  {repo_id} (replaced {occurrences} occurrence(s))")
                except Exception as exc:
                    print(f"ERROR {repo_id} (upload failed): {exc}")


if __name__ == "__main__":
    update_readmes()
