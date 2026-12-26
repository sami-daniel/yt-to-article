# yt-to-article

A command-line tool that turns a YouTube video into a PDF article that explains everything the video
says, without being a transcript. Speech recognition
and writing run on this Mac. The network is used only to download the video and, once, the models.

```sh
uv run yt-to-article "https://www.youtube.com/watch?v=..." --lang pt
```

The PDF has a summary, a table of contents, numbered links to the moments of the video,
the pictures and quotations that the video shows, and a glossary of the technical terms with the
spelling in the original alphabet.

## Requirements

- A Mac with Apple Silicon. The default model needs about 18 GB of free memory.
- [uv](https://docs.astral.sh/uv/), `ffmpeg` and Node.js 22 or newer (yt-dlp needs it for YouTube).
- [Ollama](https://ollama.com) running, with the default model:

  ```sh
  ollama pull gemma4:26b-nvfp4
  ```

The speech model (`cohere-transcribe-2.0`, 2 GB) downloads itself on the first run.

## Options

| Option | Effect |
|---|---|
| `-l`, `--lang` | Language of the article: `pt` (default), `en`, `es`, `fr`, `de`, `it` |
| `-o`, `--output` | PDF to write (ends in `.pdf`), or a folder. Default: the current folder, named after the article |
| `-m`, `--model` | Any installed Ollama model. Without vision, it only uses the sound |
| `--spoken` | Language spoken in the video, when YouTube reports it wrong |
| `--no-images` | Use only the sound, which also skips the video download |
| `--passes` | How often to go over each section. Default: 5 |
| `--interpret` | Add a box to each section with the model's own reading, marked as not from the video |
| `--fresh` | Ignore the saved steps of an earlier run |

Finished steps are saved in `~/Library/Caches/yt-to-article`. Run the same command again after an
interruption and it continues from there. If YouTube refuses to serve the video, the article is
written from the sound alone. The same command, run later, writes it again with what the video shows.

## Build an executable

```sh
./build.sh
./dist/yt-to-article "https://www.youtube.com/watch?v=..." -l pt
```

[PEX](https://docs.pex-tool.org) packs Python and all packages into one file of about 230 MB, which
unpacks itself into `~/Library/Caches` on its first run. `ffmpeg`, Node.js, Ollama and the models
still have to be installed.

## How it works

1. `youtube.py` reads the video page and downloads the audio.
2. `transcribe.py` transcribes it, with a time for every word. YouTube captions are not used.
3. `screen.py` samples the video every 2.5 seconds and keeps one frame for each different picture.
4. `agents.py` declares the agents with [Pydantic AI](https://pydantic.dev/docs/ai/). Each one has its
   instructions and a typed output, which Ollama enforces and Pydantic AI validates. `article.py` runs
   them in order:
   - the screen reader looks at each frame and copies the text on it, which joins the transcript at
     that minute, so the other agents can use it
   - the terminologist collects the terms of each part, the speller works out what each one really is
     and proposes corrections, the identifier looks again at the rare ones from what the talk says
     about them, and the proofreader has to confirm each correction
   - the lexicographer writes the glossary, and the philologist the original spelling of foreign words
   - the picture editor captions the pictures, translates their texts, picks the quotations to print
     and drops jokes
   - the divider splits the talk into sections (the chapters of the video are used when it has them),
     the untangler works out what the long spoken sentences claim, the note taker writes down
     everything that is said in each section, and the note auditor adds what the
     notes missed. The terminal lists what was left out and why
   - the writing passes go over each section, see below
   - the copy editor corrects the words that the macOS spelling checker does not know, the
     grammarian corrects slips such as a wrong agreement, and the paragrapher breaks long paragraphs
5. `render.py` and `article.typ` build the PDF with Typst. The Markdown from the model is laid out by
   [cmarker](https://typst.app/universe/package/cmarker), a Typst package bundled in `cmarker/`.

### The writing passes

`passes.py` writes each section in several passes with one job each:

1. draft: every note, in plain sentences
2. order: the thinker works out the argument and the best order, and the organizer follows it
3. connections: the connector looks for causes, contrasts and returns to earlier sections, and the
   connection checker rejects the ones that the notes do not support. What the speaker did not say
   himself is worded with care
4. clarity: the teacher writes the section anew from the plan and the notes
5. critic: a first reader says where they got lost, and the reviser repairs it. More passes repeat
   this one until there are no complaints

After every pass the text is compared with the notes in both directions: nothing may be missing, and
no sentence may say more than the talk. A version that loses points is thrown away. All versions are
kept in the `versions` folder of the cache, and the terminal shows what each pass changed.

## Limits

- The video must be spoken in one of 14 languages: Arabic, Chinese, Dutch, English, French, German,
  Greek, Italian, Japanese, Korean, Polish, Portuguese, Spanish or Vietnamese.
- The fact checker is the same model as the writer, so some mistakes get past it. The time links are
  there to check a passage against the video.
- Handwriting, inscriptions and ancient scripts are shown as pictures and never transcribed, because
  the model makes up the text. Typed Greek, Hebrew, Arabic, Sanskrit, Chinese and similar text is
  copied only when two readings agree.
- A picture that stays on the screen for less than 3 seconds can be missed.
- Greek and Hebrew spellings come from the model, which is asked twice and must agree with itself. An accent
  can still be wrong.
- An asterisk in the glossary marks a definition that comes from the model and not from the video.

## Development

```sh
uv run pytest
uv run ruff format
uv run ruff check
```
