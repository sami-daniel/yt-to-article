import re

from .transcript import norm


def misspelled(text, known, tag):
    """Lowercase words that the macOS spelling checker rejects and that `known` does not contain."""
    from AppKit import NSSpellChecker

    checker = NSSpellChecker.sharedSpellChecker()
    language = tag.replace("-", "_")
    if language not in checker.availableLanguages():
        return []

    known_words = set(re.findall(r"\w+", norm(known)))
    found = []
    # Words in italics are foreign on purpose.
    for word in dict.fromkeys(
        re.findall(r"\b[^\W\d_]{4,}\b(?!-)", re.sub(r"\*[^*\n]+\*", " ", text))
    ):
        if word != word.lower() or norm(word) in known_words:
            continue

        bad, _ = (
            checker.checkSpellingOfString_startingAt_language_wrap_inSpellDocumentWithTag_wordCount_(
                word, 0, language, False, 0, None
            )
        )
        if bad.length:
            found.append(word)

    return found
