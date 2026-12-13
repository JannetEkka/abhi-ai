"""The ISLRTC sign dictionary: which gloss words have an official sign video.

Built from ISLRTC's public Drive folder listing (see SOURCES.md). A file such as
``Abort_Cancel.mp4`` holds one sign with two English meanings, and
``A_Line_Dress.mp4`` holds one sign for a phrase. Underscores can't tell these
apart, so each file gives:

* one **headword**: the whole name ("abort cancel", "a line dress").

Splitting names into single meanings was tried and gave wrong signs ("not"
matched "Average Not Worthy of Praise"), so only exact headwords count. The
one exception is the Numbers folder, where ``10_Ten.mp4`` is safely both
"10" and "ten" (kind "number"). Real synonym files ("I_Me", "No_Not",
"House_Home") are listed by hand in ``data/aliases.csv`` (kind "alias").
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_FILE = DATA_DIR / "islrtc_drive_files.csv"
ALIAS_FILE = DATA_DIR / "aliases.csv"
VIDEO_EXTENSIONS = {"mp4", "m4v", "mpg"}
_VARIANT_RE = re.compile(r"\s*\((sign\s*\d+|explanation)\)", re.I)
_TRAILING_COPY_RE = re.compile(r"_\d+$")
_LANGUAGE_SUFFIX_RE = re.compile(r"\s*-\s*english$", re.I)
_NUMBER_FILE_RE = re.compile(r"^(\d+)_([A-Za-z_]+)$")


@dataclass(frozen=True)
class Sign:
    """One official ISLRTC sign video."""

    title: str
    drive_id: str
    folder: str

    @property
    def video_url(self) -> str:
        """Direct URL that streams the video from ISLRTC's own Drive folder."""
        return f"https://drive.google.com/uc?export=download&id={self.drive_id}"

    @property
    def preview_url(self) -> str:
        """Drive's embeddable player for the same video."""
        return f"https://drive.google.com/file/d/{self.drive_id}/preview"


@dataclass(frozen=True)
class Match:
    """The sign found for one gloss word, and how it was found."""

    word: str
    sign: Sign
    kind: str  # "headword", "number" or "alias"


def normalise(text: str) -> str:
    """Lower-case a word or phrase and collapse spaces, underscores and hyphens."""
    return re.sub(r"[\s_]+", " ", text.replace("-", " ")).strip().lower()


def clean_title(filename: str) -> str:
    """Turn a video file name into its display title, without variant markers."""
    stem = filename.rsplit(".", 1)[0]
    stem = _TRAILING_COPY_RE.sub("", stem)
    stem = _LANGUAGE_SUFFIX_RE.sub("", stem.replace("_", " "))
    return _VARIANT_RE.sub("", stem).strip()


def number_keys(filename: str) -> list[str]:
    """Return the digit and word keys for a Numbers-folder file like 10_Ten.mp4."""
    stem = _TRAILING_COPY_RE.sub("", filename.rsplit(".", 1)[0])
    match = _NUMBER_FILE_RE.match(stem)
    return [match.group(1), normalise(match.group(2))] if match else []


def _is_english_video(folder: str, filename: str) -> bool:
    """Keep English-named videos; Hindi-named copies duplicate English ones."""
    extension = filename.rsplit(".", 1)[-1].lower()
    return extension in VIDEO_EXTENSIONS and not folder.endswith("Hindi") and filename.isascii()


class Dictionary:
    """Lookup from gloss words to ISLRTC sign videos."""

    def __init__(self, rows: list[dict[str, str]], aliases: dict[str, str] | None = None) -> None:
        """Index headwords, numbers and reviewed aliases; the first video for a key wins."""
        self.headwords: dict[str, Sign] = {}
        self.numbers: dict[str, Sign] = {}
        for row in sorted(rows, key=lambda r: ("(" in r["filename"], r["folder"], r["filename"])):
            if not _is_english_video(row["folder"], row["filename"]):
                continue
            sign = Sign(clean_title(row["filename"]), row["drive_id"], row["folder"])
            self.headwords.setdefault(normalise(sign.title), sign)
            for key in number_keys(row["filename"]):
                self.numbers.setdefault(key, sign)
        self.aliases: dict[str, Sign] = {
            alias: self.headwords[target]
            for alias, target in (aliases or {}).items()
            if target in self.headwords and alias not in self.headwords
        }

    def lookup(self, word: str) -> Match | None:
        """Return the sign for a gloss word or phrase, or None if ISLRTC has none."""
        key = normalise(word)
        if key in self.headwords:
            return Match(word, self.headwords[key], "headword")
        if key in self.numbers:
            return Match(word, self.numbers[key], "number")
        if key in self.aliases:
            return Match(word, self.aliases[key], "alias")
        return None

    def __contains__(self, word: object) -> bool:
        """Return True when the word or phrase has a sign."""
        return isinstance(word, str) and self.lookup(word) is not None

    def __len__(self) -> int:
        """Return the number of distinct headwords."""
        return len(self.headwords)


@lru_cache(maxsize=1)
def load(path: Path = DATA_FILE, alias_path: Path = ALIAS_FILE) -> Dictionary:
    """Load the dictionary from the committed CSV listing and alias list."""
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    with alias_path.open(encoding="utf-8") as handle:
        aliases = {row["alias"]: row["headword"] for row in csv.DictReader(handle)}
    return Dictionary(rows, aliases)
