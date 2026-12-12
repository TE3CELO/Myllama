#!/usr/bin/env python3
"""
Download a small GGUF chat model for demo purposes.

Default: Qwen2-0.5B-Instruct Q8_0 from ModelScope.

与原版的区别：支持断点续传（先写 .part，完成后改名），
因为 500MB 的文件中途断掉很常见，重头下太浪费。
"""

import argparse
import os
import sys
import urllib.request

DEFAULT_REPO = "qwen/Qwen2-0.5B-Instruct-GGUF"
DEFAULT_REMOTE_FILE = "qwen2-0_5b-instruct-q8_0.gguf"
DEFAULT_FILE = "Qwen2-0.5B-Instruct-Q8_0.gguf"
DEFAULT_DIR = "models/chat"


def is_valid_gguf(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


def is_git_lfs_pointer(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(64).startswith(b"version https://git-lfs.github.com/spec/")
    except OSError:
        return False


def get_modelscope_download_url(repo: str, filename: str) -> str:
    return f"https://modelscope.cn/models/{repo}/resolve/master/{filename}"


def download_file(url: str, dest: str):
    """带断点续传的下载：已存在的 .part 会用 Range 接着拉。"""
    part = dest + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    headers = {"User-Agent": "Mozilla/5.0"}
    if have > 0:
        headers["Range"] = f"bytes={have}-"
        print(f"Resuming at {have / 1048576:.1f} MB")

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = resp.headers.get("Content-Range")
        total_bytes = 0
        if total and "/" in total:
            total_bytes = int(total.rsplit("/", 1)[1])
        elif resp.headers.get("Content-Length"):
            total_bytes = have + int(resp.headers["Content-Length"])
        mode = "ab" if have > 0 else "wb"
        print(f"Downloading {url}")
        print(f"  -> {dest}  ({total_bytes / 1048576:.1f} MB)")
        done = have
        last_pct = -1
        with open(part, mode) as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total_bytes > 0:
                    pct = int(done * 100 / total_bytes)
                    if pct != last_pct:
                        last_pct = pct
                        print(f"  {done / 1048576:.1f} / {total_bytes / 1048576:.1f} MB ({pct}%)",
                              flush=True)
    os.replace(part, dest)
    print()


def main():
    parser = argparse.ArgumentParser(description="Download demo GGUF chat model")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="ModelScope repo")
    parser.add_argument(
        "--remote-file",
        default=DEFAULT_REMOTE_FILE,
        help="GGUF filename in the remote ModelScope repo",
    )
    parser.add_argument("--file", default=DEFAULT_FILE, help="Local GGUF filename")
    parser.add_argument("--dir", default=DEFAULT_DIR, help="Local download directory")
    args = parser.parse_args()

    os.makedirs(args.dir, exist_ok=True)
    dest = os.path.join(args.dir, args.file)

    if os.path.exists(dest):
        size_mb = os.path.getsize(dest) / (1024 * 1024)
        if is_valid_gguf(dest):
            print(f"Model already exists: {dest} ({size_mb:.1f} MB)")
            return 0
        reason = "Git LFS pointer" if is_git_lfs_pointer(dest) else "invalid GGUF file"
        print(f"Replacing {reason}: {dest} ({size_mb:.1f} MB)")
        os.remove(dest)

    url = get_modelscope_download_url(args.repo, args.remote_file)
    try:
        download_file(url, dest)
    except Exception as e:
        print(f"Error downloading: {e}", file=sys.stderr)
        return 1

    size_mb = os.path.getsize(dest) / (1024 * 1024)
    if not is_valid_gguf(dest):
        print(f"Downloaded file is not a valid GGUF: {dest}", file=sys.stderr)
        return 1
    print(f"Downloaded: {dest} ({size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
