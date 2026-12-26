from yt_to_article.transcribe import _timed_text


def rebuild(text, *words):
    timed = _timed_text(
        {"start": 0, "text": text, "words": [{"word": w, "start": i} for i, w in enumerate(words)]}
    )
    return "".join(t for _, t in timed)


def test_symbols_that_the_aligner_skips_are_kept():
    assert (
        rebuild("So 2 + 2 = 4, and x < y.", "So", "2", "2", "4,", "and", "x", "y.")
        == "So 2 + 2 = 4, and x < y. "
    )
    assert (
        rebuild("C'est 50 % des gens ?", "C'est", "50", "des", "gens") == "C'est 50 % des gens ? "
    )


def test_words_that_could_not_be_timed_are_kept():
    assert rebuild("One two three four.", "One", "four.") == "One two three four. "
    assert rebuild("Nothing timed.") == "Nothing timed. "
