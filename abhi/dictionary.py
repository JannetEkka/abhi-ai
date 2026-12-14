"""The ISLRTC sign dictionary: which gloss words have an official sign video.

Two official ISLRTC sources, both linked from islrtc.nic.in (see SOURCES.md):

* **YouTube** (12,776 videos, used first): titles list synonyms with commas,
  e.g. "near, nearby, close by", so each part is a safe key. Videos play in
  YouTube's own embedded player, which can slow them down.
* **Google Drive** (13,987 English-named files): file names join words with
  underscores, so ``Abort_Cancel.mp4`` (two meanings) and ``A_Line_Dress.mp4``
  (one phrase) look alike. Only the whole name counts as a key. Splitting was
  tried and gave wrong signs ("not" matched "Average Not Worthy of Praise").

Numbers ("10 Ten") give both "10" and "ten". A short hand-checked list in
``data/aliases.csv`` adds Drive synonym files such as ``I_Me`` and ``No_Not``.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DRIVE_FILE = DATA_DIR / "islrtc_drive_files.csv"
YOUTUBE_FILE = DATA_DIR / "islrtc_youtube_videos.csv"
ALIAS_FILE = DATA_DIR / "aliases.csv"
VIDEO_EXTENSIONS = {"mp4", "m4v", "mpg"}
_VARIANT_RE = re.compile(r"\s*\(?\b(sign\s*\d+|explanation|\d+)\)?\s*$", re.I)
_TRAILING_COPY_RE = re.compile(r"_\d+$")
_LANGUAGE_SUFFIX_RE = re.compile(r"\s*-\s*english$", re.I)
_NUMBER_RE = re.compile(r"^(\d+)[ _]([A-Za-z][A-Za-z _]*)$")
_NOT_A_SYNONYM_LIST_RE = re.compile(r"\d|^(ch|chapter|module|unit|part|lesson)\b", re.I)
NUMBER_WORDS = frozenset(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety "
    "hundred thousand lakh crore".split()
)


@dataclass(frozen=True)
class Sign:
    """One official ISLRTC sign video."""

    title: str
    source: str  # "youtube" or "drive"
    video_id: str

    @property
    def embed_url(self) -> str:
        """URL of an embeddable player for this video at its source."""
        if self.source == "youtube":
            return f"https://www.youtube-nocookie.com/embed/{self.video_id}"
        return f"https://drive.google.com/file/d/{self.video_id}/preview"

    @property
    def page_url(self) -> str:
        """URL of the video's own page at ISLRTC's source."""
        if self.source == "youtube":
            return f"https://www.youtube.com/watch?v={self.video_id}"
        return f"https://drive.google.com/file/d/{self.video_id}/view"


@dataclass(frozen=True)
class Match:
    """The sign found for one gloss word, and how it was found."""

    word: str
    sign: Sign
    kind: str  # "headword", "number" or "alias"


def normalise(text: str) -> str:
    """Lower-case a word or phrase and collapse spaces, underscores and hyphens."""
    return re.sub(r"[\s_]+", " ", text.replace("-", " ")).strip().lower()


def strip_variant(title: str) -> str:
    """Drop variant markers such as "(Sign 2)", "sign 1" or "(1)" from a title."""
    previous = None
    while previous != title:
        previous, title = title, _VARIANT_RE.sub("", title).strip()
    return title


def clean_title(filename: str) -> str:
    """Turn a Drive file name into its display title, without variant markers."""
    stem = _TRAILING_COPY_RE.sub("", filename.rsplit(".", 1)[0])
    return strip_variant(_LANGUAGE_SUFFIX_RE.sub("", stem.replace("_", " ")))


def number_keys(title: str) -> list[str]:
    """Return the digit and word keys for a number title like "10 Ten" or "10_Ten"."""
    match = _NUMBER_RE.match(title.strip())
    if not match or not set(normalise(match.group(2)).split()) <= NUMBER_WORDS:
        return []
    return [match.group(1), normalise(match.group(2))]


def youtube_keys(title: str) -> list[str]:
    """Return the whole title and each comma-separated synonym as lookup keys."""
    title = strip_variant(re.sub(r",?\s*mp4$", "", title.strip(), flags=re.I))
    if _NOT_A_SYNONYM_LIST_RE.search(title):
        return [normalise(title.replace(",", " "))]
    parts = [strip_variant(part) for part in title.split(",")]
    if any(len(part.split()) > 4 for part in parts):
        return [normalise(title.replace(",", " "))]
    keys = [normalise(title.replace(",", " "))] + [normalise(part) for part in parts if part.strip()]
    return list(dict.fromkeys(key for key in keys if key))


def _is_english_video(folder: str, filename: str) -> bool:
    """Keep English-named videos; Hindi-named copies duplicate English ones."""
    extension = filename.rsplit(".", 1)[-1].lower()
    return extension in VIDEO_EXTENSIONS and not folder.endswith("Hindi") and filename.isascii()


class Dictionary:
    """Lookup from gloss words to ISLRTC sign videos."""

    def __init__(
        self,
        youtube_rows: list[dict[str, str]],
        drive_rows: list[dict[str, str]],
        aliases: dict[str, str] | None = None,
    ) -> None:
        """Index YouTube keys, then Drive names, numbers and aliases; the first video wins."""
        self.headwords: dict[str, Sign] = {}
        self.numbers: dict[str, Sign] = {}
        for row in sorted(youtube_rows, key=lambda r: (r["title"].count(","), len(r["title"]), r["title"])):
            if not row["title"].isascii():
                continue
            sign = Sign(strip_variant(row["title"]), "youtube", row["video_id"])
            for key in youtube_keys(row["title"]):
                self.headwords.setdefault(key, sign)
            for key in number_keys(sign.title):
                self.numbers.setdefault(key, sign)
        for row in sorted(drive_rows, key=lambda r: ("(" in r["filename"], r["folder"], r["filename"])):
            if not _is_english_video(row["folder"], row["filename"]):
                continue
            sign = Sign(clean_title(row["filename"]), "drive", row["drive_id"])
            self.headwords.setdefault(normalise(sign.title), sign)
            for key in number_keys(sign.title):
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
        """Return the number of distinct lookup keys."""
        return len(self.headwords)


def _read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV file into a list of rows."""
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@lru_cache(maxsize=1)
def load() -> Dictionary:
    """Load the dictionary from the committed listings and alias list."""
    aliases = {row["alias"]: row["headword"] for row in _read_csv(ALIAS_FILE)}
    return Dictionary(_read_csv(YOUTUBE_FILE), _read_csv(DRIVE_FILE), aliases)
