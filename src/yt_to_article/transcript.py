"""Plain-code handling of the transcript: grouping, fixing and checking words."""

import difflib
import unicodedata
from dataclasses import dataclass

# Unlike re, it knows the alphabets and letter classes of Unicode by name.
import regex as re

BLOCK_WORDS = 60
CHUNK_WORDS = 1100
SENTENCE_END = re.compile(r"\p{Sentence_Terminal}[\"'\p{Pe}\p{Pi}\p{Pf}]*\s*$")
NO_SPACES = r"\p{Han}\p{Hiragana}\p{Katakana}"
NO_WORD_END = NO_SPACES + r"\p{Hangul}"
TIME_MARK = re.compile(r" ?[\[(](\d{1,2}(?::\d{2}){1,2})[\])]")


def count_words(text):
    return len(text.split()) + len(re.findall(f"[{NO_SPACES}]", text)) // 2


@dataclass
class Block:
    """A few sentences with the time they start. The unit that sections are made of."""

    start: float
    text: str
    screen: str = ""

    @property
    def words(self):
        return count_words(self.text)

    @property
    def source(self):
        """The speech and what the video showed meanwhile."""
        return f"{self.text}\n{self.screen}" if self.screen else self.text


def clock(seconds):
    hours, rest = divmod(int(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02}:{secs:02}" if hours else f"{minutes:02}:{secs:02}"


def norm(text):
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def to_blocks(words, breaks=(), size=BLOCK_WORDS):
    """`words` are [start, text], where the text keeps the spaces that follow it.

    A block also ends at the sentence closest to each time in `breaks`, so that no block holds two
    chapters.
    """
    sentences = [i for i in range(1, len(words)) if SENTENCE_END.search(words[i - 1][1])]
    forced = {
        min(sentences, key=lambda i: abs(words[i][0] - at)) for at in breaks if sentences and at > 0
    }
    blocks, current = [], []
    for i, (start, word) in enumerate(words):
        if i in forced and current:
            blocks.append(Block(current[0][0], "".join(w for _, w in current).strip()))
            current = []

        current.append((start, word))
        long_enough = len(current) >= size and SENTENCE_END.search(word)
        if long_enough or len(current) >= size * 2:
            blocks.append(Block(current[0][0], "".join(w for _, w in current).strip()))
            current = []

    if current:
        blocks.append(Block(current[0][0], "".join(w for _, w in current).strip()))

    return blocks


def group(blocks, limit=CHUNK_WORDS):
    """Split into runs of at most `limit` words, all about the same size."""
    total = sum(b.words for b in blocks)
    count = max(1, -(-total // limit))
    groups, done = [[] for _ in range(count)], 0
    for block in blocks:
        middle = done + block.words / 2
        groups[min(count - 1, int(middle * count / total))].append(block)
        done += block.words

    return [g for g in groups if g]


def source_text(blocks):
    return "\n\n".join(f"[{clock(b.start)}] {b.source}" for b in blocks)


def without_labels(text):
    """Drop the labels of `add_screen`, which the writer sometimes copies."""
    label = r"ON SCREEN(?: \(PRINTED\))?"
    return re.sub(rf" ?\({label}\)| ?\[{label}\]|{label}:? ?", "", text)


def add_screen(blocks, shown):
    """Attach what the video showed to the speech of that moment. `shown` holds "at" and "texts"."""
    lines = [[] for _ in blocks]
    for scene in shown:
        i = max((i for i, b in enumerate(blocks) if b.start <= scene["at"]), default=0)
        lines[i] += [
            f"ON SCREEN{' (PRINTED)' if t.get('printed') else ''}: {t['text']}"
            for t in scene["texts"]
        ]

    for block, found in zip(blocks, lines):
        block.screen = "\n".join(found)


def phrase_pattern(phrase, flags=re.IGNORECASE):
    before = "" if re.match(f"[{NO_WORD_END}]", phrase) else rf"(?<![^\W{NO_WORD_END}])"
    after = "" if re.search(f"[{NO_WORD_END}]$", phrase) else rf"(?![^\W{NO_WORD_END}])"
    return re.compile(before + re.escape(phrase) + after, flags)


def mentions(text, phrase):
    return len(phrase_pattern(phrase).findall(text))


def _sound(text):
    """Make the spellings of one sound equal: a recognizer writes "Caecilian" as "Kekelian"."""
    for spelled, sound in (
        ("ae", "e"),
        ("oe", "e"),
        ("ph", "f"),
        ("ch", "k"),
        ("c", "k"),
        ("q", "k"),
        ("y", "i"),
    ):
        text = text.replace(spelled, sound)

    return text


def is_mishearing(heard, term):
    """True when `term` is a believable correction of `heard`, not a different word."""
    a, b = norm(heard).strip(), norm(term).strip()
    if a == b:
        # Only the accents differ, as in "Godel".
        return heard.strip().lower() != unicodedata.normalize("NFC", term.strip().lower())

    if re.fullmatch(f"[{NO_SPACES}]+", heard + term):
        same = sum(x == y for x, y in zip(a, b))
        return min(len(a), len(b)) > 1 and (
            len(a) == len(b) and same > 0 or difflib.SequenceMatcher(None, a, b).ratio() >= 0.5
        )

    if min(len(a), len(b)) < 4 or len(a.split()) > 4:
        return False

    # "George J. Stoney" to "George Johnstone Stoney" adds what the speaker left out.
    if re.search(r"\b\p{Lu}\.", heard):
        return False

    if a.rstrip("s") == b.rstrip("s"):
        # A plural, unless it is a name with a silent s, as in "Descarte".
        return heard[0].isupper() and len(b) > len(a)

    # Compare only what differs: a shared first name must not make two surnames look alike.
    shared = set(a.split()) & set(b.split())
    a = "".join(w for w in a.split() if w not in shared)
    b = "".join(w for w in b.split() if w not in shared)
    return difflib.SequenceMatcher(None, _sound(a), _sound(b)).ratio() > 0.6


def replace(text, heard, term):
    """Put `term` where `heard` is, and return the text with the number of replacements."""
    # A misheard "Marks" must not touch the verb "marks".
    name = heard[:1].isupper() and term[:1].isupper() and " " not in heard
    pattern = phrase_pattern(heard, 0 if name else re.IGNORECASE)
    if heard in term:
        # Leave the places that already have the right form.
        before, after = term.split(heard, 1)
        pattern = re.compile(
            (f"(?<!{re.escape(before)})" if before else "")
            + pattern.pattern
            + (f"(?!{re.escape(after)})" if after else ""),
            pattern.flags,
        )

    return pattern.subn(lambda _: term, text)


def correct(blocks, heard, term):
    """Replace a misheard form in place and return how many times it occurred."""
    count = 0
    for block in blocks:
        block.text, n = replace(block.text, heard, term)
        count += n

    return count


def first_mention(blocks, term):
    pattern = phrase_pattern(term)
    return next((b.start for b in blocks if pattern.search(b.source)), None)


def tidy_times(article, blocks):
    """Keep each time mark once per paragraph, and only marks that exist.

    Models like to guess a time between two marks.
    """
    real = {clock(b.start) for b in blocks}
    # [09:16, 09:44] is meant as two marks.
    article = re.sub(
        r"\[((?:\d{1,2}(?::\d{2}){1,2}(?:, | - |; )?){2,})\]",
        lambda m: " ".join(f"[{t}]" for t in re.findall(r"[\d:]+", m[1])),
        article,
    )

    def tidy(paragraph):
        seen = set()

        def keep(match):
            if match[1] in real and match[1] not in seen:
                seen.add(match[1])
                return f" [{match[1]}]"

            # Round brackets may hold something else, such as a Bible verse.
            return match[0] if "(" in match[0] and match[1] not in real else ""

        # Some paragraphs come back with a time that lost its brackets.
        paragraph = re.sub(
            r"(?<=\s)(\d{1,2}(?::\d{2}){1,2})$",
            lambda m: f"[{m[1]}]" if m[1] in real else m[1],
            paragraph.strip(),
        )
        paragraph = TIME_MARK.sub(keep, paragraph).strip()
        # "End. [00:10] Next" is meant as "End [00:10]. Next". An abbreviation keeps its own dot.
        return re.sub(
            r"(\p{L}\.\p{L}\.|[.!?])((?: ?(?:\[[\d:]+\]|\(\u00a7\d+\)))+)(?=\s+[\p{Lu}*]|$)",
            lambda m: f"{m[1] if len(m[1]) > 1 else ''} {m[2].strip()}{m[1][-1]}",
            paragraph,
            flags=re.M,
        )

    return "\n\n".join(filter(None, map(tidy, re.split(r"\n{2,}", article))))


def is_plausible_script(word):
    """False for text with any Latin letter and for Greek words without exactly one accent each."""
    if not re.search(r"\p{L}", word) or re.search(r"\p{Latin}", word):
        return False

    for part in word.split():
        marks = unicodedata.normalize("NFD", part)
        accents = re.findall(
            r"[\N{COMBINING GRAVE ACCENT}\N{COMBINING ACUTE ACCENT}\N{COMBINING GREEK PERISPOMENI}]",
            marks,
        )

        if re.search(r"\p{Greek}", part) and len(part) > 3 and len(accents) != 1:
            return False

    return True


def is_latin(text):
    return not re.search(r"[^\P{L}\p{Latin}]", text)


def is_readable_script(text):
    """True for the alphabets that the model was seen to copy without mistakes."""
    return not re.search(
        r"[^\P{L}\p{Latin}\p{Greek}\p{Cyrillic}\p{Hebrew}\p{Arabic}\p{Devanagari}"
        r"\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}]",
        text,
    )


def without_variants(terms):
    """Drop plurals of listed terms and surnames of people already listed by full name."""
    names = {norm(t["term"]) for t in terms}
    surnames = {
        n.split()[-1] for t in terms if t["person"] and len((n := norm(t["term"])).split()) > 1
    }

    return [
        t
        for t in terms
        if not (
            (n := norm(t["term"])).endswith("s")
            and n[:-1] in names
            or t["person"]
            and n in surnames
        )
    ]


def unsupported(article, source, known=()):
    """Numbers and names in the article that the source does not contain."""
    article = TIME_MARK.sub("", article)
    haystack = norm(" ".join([source, *known]))
    words = set(re.findall(r"\w+", haystack))
    found = [
        n for n in re.findall(r"\d+(?:[.,]\d+)*", article) if n not in words and n not in source
    ]

    for match in re.finditer(r"(?<![.!?:\n*#>\"]\s)(?<!^)(?<![\w*\"])\p{Lu}[\w'-]{2,}", article):
        if norm(match[0]) not in words:
            found.append(match[0])

    return list(dict.fromkeys(found))
