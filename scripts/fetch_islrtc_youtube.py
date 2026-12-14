"""List every video title and ID on ISLRTC's official YouTube channel.

ISLRTC links this channel from its home page as "Dictionary on Youtube". Only
titles and video IDs are read; the demo plays videos with YouTube's own
embedded player.

Usage: python scripts/fetch_islrtc_youtube.py data/islrtc_youtube_videos.csv
"""

from __future__ import annotations

import csv
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

CHANNEL_ID = "UC3AcGIlqVI4nJWCwHgHFXtg"
VIDEOS_URL = f"https://www.youtube.com/channel/{CHANNEL_ID}/videos"
BROWSE_URL = "https://www.youtube.com/youtubei/v1/browse?key={key}&prettyPrint=false"
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept-Language": "en"}


def get(url: str, body: dict[str, Any] | None = None) -> str:
    """GET or POST a URL with retries and return the text."""
    data = json.dumps(body).encode() if body is not None else None
    headers = dict(HEADERS, **({"Content-Type": "application/json"} if data else {}))
    for attempt in range(1, 5):
        try:
            request = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(request, timeout=60) as response:
                return str(response.read().decode("utf-8", "ignore"))
        except OSError as error:
            print(f"retry {attempt}: {error}", file=sys.stderr)
            time.sleep(3 * attempt)
    raise SystemExit(f"failed: {url}")


def videos_in(node: Any, found: dict[str, str]) -> list[str]:
    """Collect (video ID -> title) pairs and continuation tokens from a JSON tree."""
    tokens: list[str] = []
    stack = [node]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            video = item.get("videoRenderer")
            if isinstance(video, dict) and "videoId" in video:
                runs = video.get("title", {}).get("runs", [{}])
                found.setdefault(video["videoId"], "".join(run.get("text", "") for run in runs))
            lockup = item.get("lockupViewModel")
            if isinstance(lockup, dict) and "contentId" in lockup:
                meta = lockup.get("metadata", {}).get("lockupMetadataViewModel", {})
                found.setdefault(lockup["contentId"], str(meta.get("title", {}).get("content", "")))
            command = item.get("continuationCommand")
            if isinstance(command, dict) and "token" in command:
                tokens.append(command["token"])
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return tokens


def main() -> None:
    """Page through the channel's video list and write it to CSV."""
    page = get(VIDEOS_URL)
    key = re.search(r'"INNERTUBE_API_KEY":"([^"]+)"', page)
    version = re.search(r'"INNERTUBE_CLIENT_VERSION":"([^"]+)"', page)
    initial = re.search(r"var ytInitialData = (\{.*?\});</script>", page, re.S)
    if not (key and version and initial):
        raise SystemExit("could not read the channel page")
    found: dict[str, str] = {}
    tokens = videos_in(json.loads(initial.group(1)), found)
    context = {"client": {"clientName": "WEB", "clientVersion": version.group(1), "hl": "en"}}
    seen: set[str] = set()
    while tokens:
        token = tokens.pop()
        if token in seen:
            continue
        seen.add(token)
        body = {"context": context, "continuation": token}
        reply = json.loads(get(BROWSE_URL.format(key=key.group(1)), body))
        tokens.extend(videos_in(reply, found))
        print(f"{len(found)} videos", file=sys.stderr)
    out = Path(sys.argv[1])
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["title", "video_id"])
        writer.writerows(sorted((title, vid) for vid, title in found.items()))
    print(f"{len(found)} videos written to {out}")


if __name__ == "__main__":
    main()
