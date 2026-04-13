#!/usr/bin/env python3
"""
Download GPT-2 + MarianMT model snapshots into a local cache directory.

This enables running:
  py lm_guided_insertion.py --local-only --cache-dir <DIR>

Usage:
  py -m pip install -r requirements.txt
  py download_models.py --cache-dir D:\\hf-cache
"""

from __future__ import annotations

import argparse
from typing import List


def _download(repo_id: str, cache_dir: str) -> None:
    from huggingface_hub import snapshot_download

    print(f"Downloading {repo_id} ...")
    snapshot_download(
        repo_id=repo_id,
        cache_dir=cache_dir,
        resume_download=True,
        local_dir_use_symlinks=False,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", required=True, help="Directory to store Hugging Face cache (offline use).")
    p.add_argument(
        "--gpt2",
        default="sshleifer/tiny-gpt2",
        help='Light default. Examples: "sshleifer/tiny-gpt2", "distilgpt2", "gpt2", "gpt2-medium".',
    )
    p.add_argument("--marian", default="Helsinki-NLP/opus-mt-en-de", help="MarianMT repo id")
    args = p.parse_args()

    repos: List[str] = [args.gpt2, args.marian]
    for r in repos:
        _download(r, args.cache_dir)

    print("\nDone. You can now run offline with:")
    print(f'  py lm_guided_insertion.py --local-only --cache-dir "{args.cache_dir}"')


if __name__ == "__main__":
    main()

