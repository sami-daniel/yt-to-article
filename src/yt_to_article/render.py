"""Build the PDF. Python prepares the data, article.typ does the layout."""

import json
import shutil
import tempfile
import unicodedata
from pathlib import Path

import regex as re
import typst
from markdown_it import MarkdownIt
from PIL import Image

from .transcript import clock

HERE = Path(__file__).parent
MAX_IMAGE_SIDE = 1600
TIME_MARK = re.compile(r"\[(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\](?!\()")


def clean(text):
    """Drop invisible characters, except the two that join letters in some scripts."""
    text = re.sub(r"[^\P{C}\n\t\u200c\u200d]|[\p{Zl}\p{Zp}]", "", text)
    return unicodedata.normalize("NFC", text)


def markdown(text):
    """Text from the model, without HTML: a broken tag would stop the build."""
    return re.sub(r"<(?=[\p{L}/!?])", r"\\<", clean(text))


def inline(text):
    """One line of Markdown. A title such as "1. Origins" must not become a list."""
    return re.sub(r"^(\d*)([.)#>+-])", r"\1\\\2", " ".join(markdown(text).split()))


def _seconds(match):
    hours, minutes, seconds = (int(part or 0) for part in match.groups())
    return hours * 3600 + minutes * 60 + seconds


class References:
    """Numbers for the moments of the video that the article points to, in the order of the video."""

    def __init__(self, article):
        self.video_id, self.duration = article["video_id"], article["duration"]
        times = {int(entry["at"]) for entry in article["glossary"]}
        for section in article["sections"]:
            times |= {int(shown["at"]) for shown in [*section["figures"], *section["quotes"]]}
            times |= {int(at) for reading in section["readings"] for at in reading["at"]}
            marks = {_seconds(match) for match in TIME_MARK.finditer(section["markdown"])}
            times |= {at for at in marks if at <= self.duration}

        self.numbers = {at: i for i, at in enumerate(sorted(times), 1)}

    def url(self, at):
        return f"https://youtu.be/{self.video_id}?t={at}"

    def link(self, at):
        return f"[\\[{self.numbers[int(at)]}\\]]({self.url(int(at))})"

    def link_marks(self, text):
        return TIME_MARK.sub(
            lambda m: self.link(at) if (at := _seconds(m)) in self.numbers else m[0], text
        )


def link_sections(text, word, count):
    """Turn a mark such as (\u00a72) into a link to that section."""

    def link(match):
        number = int(match[1])
        return f"([{word} {number}](#section-{number}))" if 0 < number <= count else ""

    return re.sub(r"\(\u00a7(\d+)\)", link, text)


def insert_shown(text, shown):
    """Put a reference to each picture and quotation between paragraphs.

    They are given as (name, position from 0 to 1).
    """
    tokens = MarkdownIt().enable("table").parse(text)
    starts = [t.map[0] for t in tokens if t.level == 0 and t.map]
    lines = text.split("\n")
    # Last first, so that an insertion does not shift the later positions.
    for name, position in sorted(shown, key=lambda f: f[1], reverse=True):
        block = max(1, round(position * len(starts)))
        line = starts[block] if block < len(starts) else len(lines)
        lines[line:line] = ["", f"![]({name})", ""]

    return "\n".join(lines)


def save_image(source, target):
    """Save a smaller copy and return its width divided by its height."""
    with Image.open(source) as image:
        image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
        image.convert("RGB").save(target, quality=88)
        return image.width / image.height


def render(article, out):
    """Write the PDF and return the warnings of Typst."""
    references = References(article)
    labels = json.loads((HERE / "labels.json").read_text("utf-8"))
    lang, _, region = article["lang"].partition("-")

    with tempfile.TemporaryDirectory(prefix="article-") as folder:
        root = Path(folder)
        for file in ("article.typ", "labels.json"):
            shutil.copy(HERE / file, root)

        shutil.copytree(HERE / "cmarker", root / "cmarker")

        figures, quotes, sections = {}, {}, []
        for section in article["sections"]:
            placed = []
            for figure in section["figures"]:
                name = f"img{len(figures)}.jpg"
                figures[name] = {
                    "ratio": save_image(figure["path"], root / name),
                    "caption": inline(figure["caption"]),
                    "time": references.link(figure["at"]),
                }
                placed.append((name, figure["position"]))

            for quote in section["quotes"]:
                name = f"quote{len(quotes)}"
                quotes[name] = {
                    "text": clean(quote["text"]),
                    "translation": clean(quote["translation"]),
                    "rtl": bool(re.match(r"\P{L}*[\p{Hebrew}\p{Arabic}]", quote["text"])),
                    "time": references.link(quote["at"]),
                }
                placed.append((name, quote["position"]))

            body = references.link_marks(markdown(section["markdown"]))
            body = link_sections(body, labels[lang]["section"], len(article["sections"]))
            sections.append(
                {
                    "title": inline(section["title"]),
                    "body": insert_shown(body, placed),
                    "readings": [
                        f"{markdown(r['text'])} {' '.join(map(references.link, r['at']))}"
                        for r in section["readings"]
                    ],
                }
            )

        doc = {
            "lang": lang,
            "region": region or None,
            "title": clean(article["title"]),
            "subtitle": clean(article["subtitle"]),
            "channel": clean(article["channel"]),
            "url": f"https://youtu.be/{article['video_id']}",
            "duration": clock(article["duration"]).removeprefix("0"),
            "abstract": markdown(article["abstract"]),
            "sections": sections,
            "figures": figures,
            "quotes": quotes,
            "glossary": [
                {
                    "term": clean(entry["term"]),
                    "original": clean(entry["original"]),
                    "definition": inline(entry["definition"]),
                    "added": entry["added"],
                    "time": references.link(entry["at"]),
                }
                for entry in article["glossary"]
            ],
        }
        (root / "article.json").write_text(json.dumps(doc, ensure_ascii=False), "utf-8")
        pdf, warnings = typst.compile_with_warnings(
            root / "article.typ", root=root, font_paths=[HERE / "fonts"], format="pdf"
        )

    partial = out.with_suffix(".pdf.part")
    partial.write_bytes(pdf)
    partial.replace(out)
    return [warning.message for warning in warnings]
