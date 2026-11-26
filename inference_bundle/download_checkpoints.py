"""Download every best.pt (never datasets or last.pt) from the three HF repos."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import hf_hub_download

from catalog import check_local, remote_catalog, save_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent / "checkpoints")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    root = args.root.resolve()
    entries = remote_catalog()
    present, missing = check_local(root, entries)
    print(f"Remote best.pt: {len(entries)}; already verified: {len(present)}; missing/size mismatch: {len(missing)}", flush=True)

    if not args.verify_only and missing:
        def fetch(entry: dict) -> str:
            hf_hub_download(
                repo_id=entry["repo"], repo_type="dataset", filename=entry["remote_path"],
                local_dir=root / entry["dataset"],
            )
            return entry["local_path"]

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            tasks = {pool.submit(fetch, entry): entry for entry in missing}
            for index, task in enumerate(as_completed(tasks), start=1):
                task.result()
                if index % 20 == 0 or index == len(tasks):
                    print(f"Downloaded {index}/{len(tasks)} missing checkpoints", flush=True)

    present, missing = check_local(root, entries)
    save_manifest(root, present)
    total_gib = sum(entry["size_bytes"] for entry in present) / (1024 ** 3)
    print(f"Verified {len(present)}/{len(entries)} best.pt; {total_gib:.2f} GiB; manifest: {root / 'manifest.json'}", flush=True)
    if missing:
        for entry in missing[:10]:
            print("MISSING", entry["local_path"], flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
