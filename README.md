# yt-to-article

Turns a YouTube video into a PDF article that explains what the video says. Everything runs on your
Mac, with no account and no API key.

## Install

You need a Mac with Apple Silicon, about 18 GB of free memory and 20 GB of free disk space.

1. Install the tools with [Homebrew](https://brew.sh):

   ```sh
   brew install uv ffmpeg node
   ```

2. Install [Ollama](https://ollama.com/download) and open it. It runs the model that writes the
   article.

3. Download this project:

   ```sh
   git clone https://github.com/sami-daniel/yt-to-article
   cd yt-to-article
   ```

You do not have to download any model yourself. The first run fetches the two it needs: one that
writes (16 GB) and one that recognizes speech (2 GB).

## Use

```sh
uv run yt-to-article "https://www.youtube.com/watch?v=..." --lang en
```

The PDF appears in the current folder. It has:

- a summary and a table of contents
- the article, with the pictures and quotations that the video shows
- numbered links that open the video at the moment a passage comes from
- a glossary of the technical terms

Expect roughly two hours for a one-hour video. The terminal shows the progress. If you stop it, run
the same command again and it continues from the last finished step.

## Options

| Option | Effect |
|---|---|
| `-l`, `--lang` | Language of the article: `pt` (default), `en`, `es`, `fr`, `de` or `it` |
| `-o`, `--output` | Where to write the PDF: a file name that ends in `.pdf`, or a folder |
| `--passes` | How many times to go over each section (default: 5). Fewer is faster, more is better written |
| `--interpret` | Add a note to each section with the model's own interpretation, kept apart from the article |
| `--no-images` | Use only the sound of the video |
| `--spoken` | Language spoken in the video, such as `en`, when it is detected wrong |
| `-m`, `--model` | Another Ollama model, which you download yourself with `ollama pull` |
| `--fresh` | Start again from zero |

## Single executable

To run the tool without `uv` and from any folder, build it as one file:

```sh
./build.sh
./dist/yt-to-article "https://www.youtube.com/watch?v=..." --lang en
```

It still needs `ffmpeg`, Node.js and Ollama.

## How it works

1. It transcribes the sound and corrects names and technical terms that were misheard.
2. It looks at what the video shows, such as pictures, slides and quotations.
3. It takes notes of everything that is said.
4. It writes each section from those notes in several passes: a draft, a better order, the
   connections between ideas, clearer wording, and a critical reading.
5. It compares every version with the notes, to catch what was lost and what was made up.

## Limits

- The video must be spoken in Arabic, Chinese, Dutch, English, French, German, Greek, Italian,
  Japanese, Korean, Polish, Portuguese, Spanish or Vietnamese.
- The model checks its own work, so some mistakes remain. Follow the numbered links before you quote
  a passage.
- The title, the summary and the speaker's name can be wrong when the description of the video is
  about something else.
- Words in Greek, Hebrew and other alphabets can have a wrong accent or letter.
- Handwriting and ancient inscriptions appear as pictures and are not transcribed.

## Development

```sh
uv run pytest
uv run ruff check
uv run ruff format
```
