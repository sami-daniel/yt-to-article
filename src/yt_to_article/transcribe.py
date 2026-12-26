import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

from .errors import AppError

MODEL = "mlx-community/cohere-transcribe-2.0-6bit"
LANGUAGES = {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}


def is_downloaded():
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(MODEL, "model.safetensors"), str)


def _words(wav, language):
    # The progress bars of the download would break the ones on screen.
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    import mlx.core as mx
    from mlx_audio.stt import load

    # Without a limit the MLX buffer cache doubles the footprint and saves no time.
    mx.set_cache_limit(512 * 1024 * 1024)
    result = load(MODEL).generate(
        wav, language=language, transcript_mode="clean", word_timestamps=True
    )
    return [word for segment in result.segments for word in _timed_text(segment)]


def _timed_text(segment):
    """[start, text] for each word, with the symbols and punctuation that the aligner leaves out."""
    text, cursor, words = segment["text"], 0, []
    for w in segment["words"]:
        word = w["word"].strip()
        at = text.find(word, cursor) if word else -1
        if at < 0:
            continue

        if words:
            words[-1][1] += text[cursor:at]
        else:
            word = text[:at].lstrip() + word

        cursor = at + len(w["word"].strip())
        words.append([float(w["start"]), word])

    if words:
        words[-1][1] += text[cursor:].rstrip() + " "
    elif text.strip():
        words.append([float(segment["start"]), text.strip() + " "])

    return words


def transcribe(wav, language):
    """Return [start, text] pairs. `language` is None to let the model detect it."""
    # A child process gives all of its memory back before the writing model loads.
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        try:
            words = pool.submit(_words, str(wav), language or "auto").result()
        except BrokenProcessPool as exc:
            raise AppError(
                "the transcription process was killed, probably for lack of memory"
            ) from exc
        except Exception as exc:
            raise AppError(f"transcription failed: {exc}") from exc

    if len(words) < 30:
        raise AppError("found almost no speech in this video")

    return words
