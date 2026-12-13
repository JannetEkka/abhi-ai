"""Fetch the file list of ISLRTC's public ISL dictionary folder on Google Drive.

ISLRTC links this folder from its home page ("Dictionary on Google Drive").
Only names and Drive file IDs are read; no video is downloaded.

Usage: python scripts/fetch_islrtc_list.py data/islrtc_drive_files.csv
"""

from __future__ import annotations

import csv
import html
import re
import sys
import time
import urllib.request
from collections import deque
from pathlib import Path

ROOT_FOLDER_ID = "1U-Pr4r1-cupgNOOq9NH_uTsQnPSVEKco"
LIST_URL = "https://drive.google.com/embeddedfolderview?id={folder_id}"
ENTRY_RE = re.compile(
    r'<div class="flip-entry" id="entry-([\w-]+)".*?<a href="([^"]+)"'
    r'.*?class="flip-entry-title">([^<]+)<',
    re.S,
)


def fetch_folder_page(folder_id: str, attempts: int = 4) -> str:
    """Return the HTML listing for one public Drive folder, retrying on errors."""
    for attempt in range(1, attempts + 1):
        try:
            url = LIST_URL.format(folder_id=folder_id)
            with urllib.request.urlopen(url, timeout=60) as response:
                return str(response.read().decode("utf-8", "ignore"))
        except OSError as error:
            print(f"retry {folder_id}: {error}", file=sys.stderr)
            time.sleep(3 * attempt)
    raise SystemExit(f"could not list folder {folder_id}")


def walk(root_id: str) -> list[tuple[str, str, str]]:
    """Walk the folder tree breadth first; return (folder path, file name, file ID)."""
    files: list[tuple[str, str, str]] = []
    queue: deque[tuple[str, str]] = deque([(root_id, "")])
    while queue:
        folder_id, path = queue.popleft()
        for match in ENTRY_RE.finditer(fetch_folder_page(folder_id)):
            entry_id = match.group(1)
            href, name = html.unescape(match.group(2)), html.unescape(match.group(3))
            if "/folders/" in href:
                queue.append((entry_id, f"{path}/{name.strip()}".strip("/")))
            else:
                files.append((path, name, entry_id))
        print(f"{path or '(root)'}: {len(files)} files so far", file=sys.stderr)
    return files


def main() -> None:
    """Write the folder listing to the CSV path given on the command line."""
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = walk(ROOT_FOLDER_ID)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["folder", "filename", "drive_id"])
        writer.writerows(sorted(rows))
    print(f"{len(rows)} files written to {out}")


if __name__ == "__main__":
    main()
