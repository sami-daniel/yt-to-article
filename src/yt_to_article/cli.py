import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Column

from .errors import AppError
from .transcript import Block, add_screen, clock, count_words, to_blocks

# Pydantic AI prints a banner and looks for updates online unless told not to, before its first
# import.
os.environ["PYDANTIC_AI_NO_BANNER"] = "1"
os.environ["PYDANTIC_AI_NO_VERSION_CHECK"] = "1"

from . import article, passes  # noqa: E402
from .llm import (  # noqa: E402
    DEFAULT_MODEL,
    DEFAULT_MODEL_SIZE,
    LocalModel,
    NoUsableReply,
    download_default_model,
)

CACHE = Path.home() / "Library/Caches/yt-to-article"
LANGUAGES = {
    "pt": ("Brazilian Portuguese", "pt-BR"),
    "en": ("English", "en"),
    "es": ("Spanish", "es"),
    "fr": ("French", "fr"),
    "de": ("German", "de"),
    "it": ("Italian", "it"),
}
MIN_FIGURES = 12
SECONDS_PER_FIGURE = 180
# Part of every cache key. Raise it when a prompt or the shape of a saved step changes.
STEPS_VERSION = 20
DEFAULT_PASSES = 5
console = Console(highlight=False)


class Workdir:
    """Results of finished steps, so that an interrupted run continues where it stopped."""

    def __init__(self, path):
        self.path = path
        path.mkdir(parents=True, exist_ok=True)

    def step(self, name, inputs, compute):
        digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:12]
        file = self.path / f"{name}-{digest}.json"
        if file.exists():
            return json.loads(file.read_text("utf-8"))

        # Through JSON, so that a fresh result has the same shape as a cached one.
        text = json.dumps(compute(), ensure_ascii=False)
        partial = file.with_suffix(".part")
        partial.write_text(text, "utf-8")
        partial.replace(file)
        return json.loads(text)

    def keep_text(self, name, text):
        """A copy for people, to compare the versions of a section."""
        folder = self.path / "versions"
        folder.mkdir(exist_ok=True)
        (folder / f"{name}.md").write_text(text, "utf-8")


class Steps:
    """One progress line per step."""

    def __init__(self, progress, total):
        self.progress, self.total, self.number = progress, total, 0

    def start(self, title, measured=True):
        self.number += 1
        self.title = f"[dim]{self.number}/{self.total}[/] {title}"
        self.task = self.progress.add_task(self.title, total=1 if measured else None, note="")

    def advance(self, amount):
        self.progress.advance(self.task, amount)

    def set(self, fraction):
        self.progress.update(self.task, completed=fraction)

    def say(self, text, style="dim"):
        """Print a line above the progress bars."""
        self.progress.console.print(escape(text), style=style)

    def note(self, text):
        self.progress.update(self.task, note=escape(text))

    def finish(self, note=""):
        self.progress.update(self.task, total=1, completed=1, note=escape(note))
        self.progress.stop_task(self.task)


def file_name(title):
    return (
        re.sub(r"\s+", " ", re.sub(r'[/\\:*?"<>|\x00-\x1f]', " ", title)).strip(" .")[:100]
        or "article"
    )


def transcribe_step(work, meta, spoken, steps):
    from .transcribe import MODEL, is_downloaded, transcribe
    from .youtube import download_audio

    def compute():
        steps.start("Downloading the audio")
        wav = download_audio(meta["id"], work.path, steps.set)
        steps.finish()
        steps.start("Transcribing", measured=False)
        if not is_downloaded():
            steps.note("downloading the speech model first, 2 GB")

        words = transcribe(wav, spoken)
        wav.unlink()
        return words

    before = steps.number
    words = work.step("words", [2, MODEL, spoken], compute)
    if steps.number == before:
        steps.start("Downloading the audio")
        steps.finish("cached")
        steps.start("Transcribing")

    steps.finish(f"{len(words)} words")
    return to_blocks(words, [c["start"] for c in meta["chapters"]])


def screen_step(work, meta, llm, steps, notices):
    """What the video shows, as [{"at", "path", "frames", "shows", "box", "texts"}]."""
    from . import screen
    from .youtube import download_video

    def compute():
        video = download_video(meta["id"], work.path, lambda f: steps.set(f * 0.1))
        found, left_out = screen.scenes(video, work.path, lambda f: steps.advance(f * 0.15))
        shown, failed = [], 0
        for i, scene in enumerate(found):
            steps.note(f"picture {i + 1} of {len(found)}")
            encode = partial(screen.encode, scene["path"])
            try:
                read = article.read_screen(llm, encode, scene["text"])
            except NoUsableReply:
                read, failed = None, failed + 1

            if read:
                keep = work.path / f"screen-{int(scene['at'])}.jpg"
                shutil.copy(scene["path"], keep)
                shown.append(
                    {"at": scene["at"], "path": str(keep), "frames": scene["frames"]} | read
                )

            steps.advance(0.75 / len(found))

        if found and failed == len(found):
            raise NoUsableReply("the model could not read any picture")

        video.unlink()
        shutil.rmtree(work.path / "frames")
        return {"shown": shown, "failed": failed, "left_out": left_out}

    steps.start("Looking at the video")
    try:
        result = work.step("screen", [STEPS_VERSION, llm.name], compute)
    except (AppError, subprocess.CalledProcessError, OSError, ValueError) as exc:
        notices.append(
            f"The article only uses the sound: {exc}. Run the same command again later to add what"
            " the video shows."
        )
        steps.finish("skipped")
        return []

    if missed := result["failed"] + result["left_out"]:
        notices.append(f"{missed} pictures of the video were not read.")

    steps.finish(f"{len(result['shown'])} pictures")
    return result["shown"]


def caption_step(work, meta, llm, blocks, shown, language, base, steps):
    """The pictures and the quotations to print."""
    from . import screen

    steps.start("Captioning the pictures")
    captioned = work.step(
        "captions", base, lambda: article.caption(llm, shown, blocks, language, steps.advance)
    )
    add_screen(blocks, captioned)
    quotes = [{"at": s["at"]} | t for s in captioned for t in s["texts"] if t["printed"]]
    figures = [s | {"text": [t["text"] for t in s["texts"]]} for s in captioned if s["caption"]]
    limit = max(MIN_FIGURES, round(meta["duration"] / SECONDS_PER_FIGURE))
    chosen = screen.spread(figures, limit)
    for figure in chosen:
        cropped = work.path / f"figure-{int(figure['at'])}.jpg"
        screen.crop(figure["path"], figure["box"], cropped)
        figure["path"] = str(cropped)

    steps.finish(f"{len(chosen)} pictures, {len(quotes)} quotations")
    return chosen, quotes


def place(items, start, end):
    """The pictures or quotations of one section, with their position in it from 0 to 1."""
    return [
        item | {"position": (item["at"] - start) / max(1, end - start)}
        for item in items
        if start <= item["at"] < end
    ]


def check_output(path):
    """Find out before an hour of work, not after it, that the PDF cannot be written."""
    folder = path if path.is_dir() or path.suffix.lower() != ".pdf" else path.parent
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise AppError(f"cannot create {folder}: {exc.strerror}") from exc

    if not os.access(folder, os.W_OK):
        raise AppError(f"cannot write in {folder}")


def model_step(progress):
    """Download the default model the first time, with a line of its own above the steps."""
    task = None

    def show(arrived):
        nonlocal task
        if task is None:
            task = progress.add_task("Downloading the model", total=DEFAULT_MODEL_SIZE, note="")

        note = f"{arrived / 1e9:.1f} of {DEFAULT_MODEL_SIZE / 1e9:.1f} GB, only the first time"
        progress.update(task, completed=arrived, note=note)

    download_default_model(show)
    if task is not None:
        progress.update(task, completed=DEFAULT_MODEL_SIZE, note="")
        progress.stop_task(task)


def build(args, progress):
    from .transcribe import LANGUAGES as SPOKEN
    from .youtube import probe, video_id

    check_output(args.output)
    if args.model == DEFAULT_MODEL:
        model_step(progress)

    llm = LocalModel(args.model)

    with_images = args.images and llm.vision
    steps = Steps(progress, 10 if with_images else 8)
    steps.start("Reading the video page", measured=False)
    saved = CACHE / (video_id(args.url) or "unknown") / "video.json"
    try:
        meta = probe(args.url)
    except AppError:
        # The page is not needed again to finish a video that was started before.
        if args.fresh or not saved.exists():
            raise

        meta = json.loads(saved.read_text("utf-8"))

    steps.finish(f"{meta['title'][:60]} ({clock(meta['duration'])})")
    if args.images and not llm.vision:
        console.print(
            f"[yellow]{llm.name} cannot see images, the article will only use the sound[/]"
        )

    spoken = (args.spoken or meta["language"] or "").split("-")[0].lower() or None
    if spoken and spoken not in SPOKEN:
        raise AppError(f"the speech model does not cover the language of this video ({spoken})")

    work = Workdir(CACHE / meta["id"])
    if args.fresh:
        shutil.rmtree(work.path)
        work = Workdir(work.path)

    (work.path / "video.json").write_text(json.dumps(meta, ensure_ascii=False), "utf-8")
    blocks = transcribe_step(work, meta, spoken, steps)

    def check_memory():
        if missing := llm.memory_shortfall():
            console.print(
                f"[yellow]Memory is about {missing} GB short for {llm.name}. It may run very"
                " slowly: close other programs or pass a smaller --model[/]"
            )

    llm.before_first_call = check_memory
    try:
        write(args, work, meta, llm, blocks, spoken, with_images, steps)
    finally:
        llm.unload()


def write(args, work, meta, llm, blocks, spoken, with_images, steps):
    from .render import render

    language, tag = LANGUAGES[args.lang]
    notices = []
    shown = screen_step(work, meta, llm, steps, notices) if with_images else []
    add_screen(blocks, shown)
    base = [STEPS_VERSION, llm.name, args.lang, spoken, shown]

    def study():
        result = article.study(llm, meta, blocks, steps.advance)
        return result | {"blocks": [[b.start, b.text, b.screen] for b in blocks]}

    steps.start("Studying the terms")
    studied = work.step("study", base, study)
    blocks = [Block(*saved) for saved in studied["blocks"]]
    fixes = studied["fixes"]
    steps.finish(f"{len(studied['terms'])} terms, {len(fixes)} corrected")

    steps.start("Writing the glossary")
    defined = work.step(
        "glossary",
        base,
        lambda: article.define(
            llm,
            meta,
            blocks,
            studied["terms"],
            language,
            steps.advance,
            tag,
            translate=spoken != args.lang,
        ),
    )
    glossary = defined["entries"]
    steps.finish(f"{len(glossary)} entries")
    if studied["dropped_terms"]:
        notices.append(
            f"The glossary keeps the {article.MAX_TERMS} main terms, {studied['dropped_terms']}"
            " others were left out."
        )

    if defined["undefined"]:
        notices.append(f"Terms left without a definition: {', '.join(defined['undefined'])}")

    figures, quotes = [], []
    if with_images:
        figures, quotes = caption_step(work, meta, llm, blocks, shown, language, base, steps)

    def notes():
        ranges = article.cut(llm, meta, blocks)
        sections = []
        for first, end in ranges:
            taken = passes.take_notes(llm, blocks[first:end], blocks[:first])
            title = passes.name_section(
                llm, taken["notes"], [s["title"] for s in sections], glossary, language
            )
            sections.append({"first": first, "end": end, "title": title or meta["title"]} | taken)
            steps.advance(1 / (len(ranges) + 1))

        return article.headline(llm, meta, sections, language) | {"sections": sections}

    steps.start("Taking notes")
    outline = work.step("notes", base, notes)
    sections = outline["sections"]
    for section in sections:
        for cut in section["left_out"]:
            steps.say(f"  left out [{clock(cut['at'])}] {cut['reason']}: {cut['what']}")

    steps.finish(f"{sum(len(s['notes']) for s in sections)} notes, {len(sections)} sections")

    steps.start("Writing")
    for i, section in enumerate(sections):
        steps.say(f"Section {i + 1} of {len(sections)}: {section['title']}", "bold")
        writing = passes.Section(llm, outline, sections, i, blocks, glossary, language, tag)
        state = None
        for number in range(1, args.passes + 1):
            steps.note(f"section {i + 1} of {len(sections)}, pass {number}")
            state = work.step(
                f"section{i + 1}-pass{number}", base, partial(writing.advance, number, state)
            )
            work.keep_text(f"section{i + 1}-pass{number}", state["text"])
            steps.say(f"  {number} {state['name']}: {count_words(state['text'])} words")
            for line in state["log"]:
                steps.say(f"      {line}")

            steps.set((i + number / args.passes) / len(sections))
            if state["done"]:
                break

        section["markdown"] = work.step(
            f"section{i + 1}-final", [*base, state["text"]], partial(writing.finish, state)
        )
        section["readings"] = (
            work.step(f"section{i + 1}-reading", base, writing.interpret) if args.interpret else []
        )
        notices += [
            f'Not in "{section["title"]}" in full: {what} [{clock(section["notes"][n]["at"])}]'
            for n, what in state["lost"]
        ]
        notices += [f'Doubtful passage left in "{section["title"]}": {p}' for p in state["unfixed"]]

    steps.finish(f"{sum(count_words(s['markdown']) for s in sections)} words")

    steps.start("Building the PDF", measured=False)
    abstract = work.step(
        "abstract",
        [*base, [s["markdown"] for s in sections]],
        lambda: article.summarize(llm, outline["title"], sections, language, tag),
    )
    ends = [blocks[s["first"]].start for s in sections[1:]] + [meta["duration"] + 1]
    starts = [0, *ends[:-1]]
    out = (
        args.output / f"{file_name(outline['title'])}.pdf" if args.output.is_dir() else args.output
    )
    content = {
        "lang": tag,
        "video_id": meta["id"],
        "duration": meta["duration"],
        "title": outline["title"],
        "subtitle": outline["subtitle"],
        "channel": meta["channel"],
        "abstract": abstract,
        "sections": [
            {
                "title": s["title"],
                "markdown": s["markdown"],
                "readings": s["readings"],
                "figures": place(figures, start, end),
                "quotes": place(quotes, start, end),
            }
            for s, start, end in zip(sections, starts, ends)
        ],
        "glossary": [
            {
                "term": (
                    g["translated"]
                    if g["translated"].lower() == g["term"].lower()
                    else f"{g['translated']} ({g['term']})"
                ),
                "original": g["original"],
                "definition": g["definition"],
                "added": not g["from_talk"],
                "at": int(g["at"]),
            }
            for g in glossary
        ],
    }
    try:
        notices += [f"PDF: {warning}" for warning in render(content, out)]
    except OSError as exc:
        raise AppError(f"cannot write {out}: {exc}") from exc

    steps.finish()

    if fixes:
        console.print("\nTerms corrected in the transcript, worth a listen if one looks wrong:")
        for f in fixes:
            console.print(
                f"  [dim]{clock(f['at'])}[/] {escape(f['heard'])} -> [bold]{escape(f['term'])}[/]"
            )

    for notice in notices:
        console.print(f"[yellow]{escape(notice)}[/]")

    console.print(f"\n[green]Done:[/] {escape(str(out))}", soft_wrap=True)


def main():
    parser = argparse.ArgumentParser(
        prog="yt-to-article",
        description="Turn a YouTube video into a structured PDF article, using only local models.",
    )
    parser.add_argument("url", help="link of the video")
    parser.add_argument(
        "-l",
        "--lang",
        choices=LANGUAGES,
        default="pt",
        help="language of the article (default: pt)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("."),
        help="PDF to write, or a folder (default: this folder, named after the article)",
    )
    parser.add_argument(
        "-m", "--model", default=DEFAULT_MODEL, help=f"Ollama model (default: {DEFAULT_MODEL})"
    )
    parser.add_argument(
        "--spoken",
        metavar="CODE",
        help="language spoken in the video, when YouTube reports it wrong",
    )
    parser.add_argument(
        "--no-images", dest="images", action="store_false", help="use only the sound of the video"
    )
    parser.add_argument(
        "--passes",
        type=int,
        default=DEFAULT_PASSES,
        help="how often to go over each section: draft, order, connections, clarity, and then a"
        f" critic for as long as it has complaints (default: {DEFAULT_PASSES})",
    )
    parser.add_argument(
        "--interpret",
        action="store_true",
        help="add a box to each section with the model's own reading, apart from the article",
    )
    parser.add_argument(
        "--fresh", action="store_true", help="ignore the saved steps of an earlier run"
    )
    args = parser.parse_args()
    if args.passes < 1:
        parser.error("--passes must be at least 1")

    for tool in ("ffmpeg", "node"):
        if not shutil.which(tool):
            sys.exit(f"error: {tool} not found, install it and try again")

    started = time.monotonic()
    columns = (
        SpinnerColumn(finished_text="[green]ok[/]"),
        TextColumn("{task.description}", table_column=Column(no_wrap=True, min_width=35)),
        BarColumn(bar_width=12),
        TimeElapsedColumn(),
        TextColumn(
            "[dim]{task.fields[note]}",
            table_column=Column(ratio=1, no_wrap=True, overflow="ellipsis"),
        ),
    )
    try:
        with Progress(*columns, console=console, expand=True) as progress:
            build(args, progress)

        console.print(f"[dim]{clock(time.monotonic() - started)} in total[/]")
    except AppError as exc:
        console.print(f"[red]error:[/] {escape(str(exc))}")
        sys.exit(1)
    except KeyboardInterrupt:
        console.print(
            "\nStopped. Run the command again, without --fresh, to continue from the last finished"
            " step."
        )
        sys.exit(130)
