"""The steps that turn a transcript into an article.

The agents write and judge, plain code decides what to keep.
"""

import difflib
import unicodedata

import regex as re

from . import agents
from .llm import NoUsableReply
from .spelling import misspelled
from .transcript import (
    clock,
    correct,
    count_words,
    first_mention,
    group,
    is_latin,
    is_mishearing,
    is_plausible_script,
    is_readable_script,
    mentions,
    norm,
    phrase_pattern,
    replace,
    source_text,
    unsupported,
    without_variants,
)

MAX_TERMS = 40
MIN_SECTION = 250
MAX_SECTION = 1400


def _script(word):
    word = unicodedata.normalize("NFC", word.strip())
    return word if is_plausible_script(word) else ""


def _about(meta):
    chapters = "\n".join(f"[{clock(c['start'])}] {c['title']}" for c in meta["chapters"][:40])
    return (
        f"VIDEO TITLE: {meta['title']}\nCHANNEL: {meta['channel']}\n"
        f"DESCRIPTION:\n{meta['description'][:1500]}\n"
        + (f"CHAPTERS:\n{chapters}\n" if chapters else "")
    )


def study(llm, meta, blocks, on_step):
    """Collect the terms of the talk and fix the misheard ones in place."""
    chunks = group(blocks)
    heard = {}
    for chunk in chunks:
        for term in llm.ask(
            agents.terminologist, f"{_about(meta)}\nTRANSCRIPT PART:\n{source_text(chunk)}"
        ).terms:
            if norm(term).strip() and mentions(source_text(chunk), term.strip()):
                heard.setdefault(norm(term.strip()), term.strip())

        on_step(0.5 / len(chunks))

    # All parts together, because one person may be spelled differently in each.
    names = sorted(heard.values(), key=lambda t: norm(t).split()[-1:])
    batches = [names[i : i + 12] for i in range(0, len(names), 12)]
    spellings = []
    for batch in batches:
        spellings += spell(llm, meta, blocks, names, batch)
        on_step(0.4 / len(batches))

    spellings = _second_look(llm, meta, blocks, spellings)
    on_step(0.1)

    fixes = []
    for wrong, right in confirm_fixes(llm, meta, blocks, spellings):
        at = first_mention(blocks, wrong)
        if count := correct(blocks, wrong, right):
            fixes.append({"heard": wrong, "term": right, "count": count, "at": at})

    terms = {}
    for s in spellings:
        term = s.heard
        for fix in fixes:
            term, _ = replace(term, fix["heard"], fix["term"])

        at = first_mention(blocks, term)
        if at is None or not s.explain:
            continue

        entry = terms.setdefault(
            norm(term), {"term": term, "original": "", "at": at, "person": s.person}
        )
        entry["uses"] = sum(mentions(b.source, term) for b in blocks)
        entry["original"] = entry["original"] or _script(s.original_script)

    ranked = sorted(
        without_variants(terms.values()), key=lambda t: (-bool(t["original"]), -t["uses"], t["at"])
    )
    return {
        "terms": sorted(ranked[:MAX_TERMS], key=lambda t: t["at"]),
        "dropped_terms": max(0, len(ranked) - MAX_TERMS),
        "fixes": sorted(fixes, key=lambda f: f["at"]),
    }


def spell(llm, meta, blocks, names, batch):
    """What each term really is. A term that the model skips twice stays as it was heard."""
    found = {}
    for _ in range(2):
        missing = [t for t in batch if t not in found]
        if not missing:
            break

        listed = []
        for term in missing:
            alike = [n for n in names if n != term and _alike(n, term)]
            similar = f"SIMILAR TERMS IN THIS TALK: {'; '.join(alike)}\n" if alike else ""
            listed.append(
                f"TERM: {term}\n{similar}"
                + "\n".join(f"EXCERPT: {e}" for e in _contexts(blocks, term))
            )

        wanted = {norm(t): t for t in missing}
        for s in llm.ask(agents.speller, f"{_about(meta)}\n" + "\n\n".join(listed)).spellings:
            if term := wanted.get(norm(s.heard.strip())):
                found.setdefault(term, s.model_copy(update={"heard": term}))

    return [
        found.get(t)
        or agents.Spelling(
            heard=t, identity="", correct=t, original_script="", person=False, explain=True
        )
        for t in batch
    ]


def _second_look(llm, meta, blocks, spellings):
    """Ask again about the rare terms that seemed right.

    A misheard name can look like a real one, so this starts from what the talk says about it.
    """
    rare = [
        s
        for s in spellings
        if s.explain
        and norm(s.correct) == norm(s.heard)
        and sum(mentions(b.source, s.heard) for b in blocks) <= 2
    ]
    rare.sort(key=lambda s: first_mention(blocks, s.heard) or 0)
    again = {}
    for start in range(0, len(rare), 3):
        batch = [s.heard for s in rare[start : start + 3]]
        listed = "\n\n".join(
            f"TERM: {t}\n" + "\n".join(f"EXCERPT: {e}" for e in _contexts(blocks, t)) for t in batch
        )
        for found in llm.ask(agents.identifier, f"{_about(meta)}\n{listed}").identities:
            # A name that the talk also uses is somebody else: Elisha is not a misheard Elijah.
            if not any(mentions(b.source, found.correct.strip()) for b in blocks):
                again[norm(found.heard)] = found

    return [
        s.model_copy(update={"correct": found.correct, "identity": found.described})
        if (found := again.get(norm(s.heard))) and found.correct.strip()
        else s
        for s in spellings
    ]


def _alike(a, b):
    """True when the last words, the surnames in a name, sound close enough to be one word."""
    a, b = norm(a).split()[-1:], norm(b).split()[-1:]
    return bool(a and b) and difflib.SequenceMatcher(None, a[0], b[0]).ratio() >= 0.75


def _contexts(blocks, term, words=30, limit=3):
    """The words around the first mentions, one excerpt for each paragraph."""
    found = []
    for block in blocks:
        at = phrase_pattern(term).search(block.source)
        if at and len(found) < limit:
            before = block.source[: at.start()].split()[-words:]
            after = block.source[at.end() :].split()[:words]
            found.append(" ".join([*before, at.group(), *after]))

    return found


def _same_length(heard, term):
    """The words of `term` that match `heard`: a surname must not grow into the full name."""
    words, size = term.split(), len(heard.split())
    if size > 1:
        # One word that was heard as two: "El Yom" is Elyon, even if its full name is El Elyon.
        whole, first = norm(heard).replace(" ", ""), norm(heard.split()[0])
        for word in words:
            alike = difflib.SequenceMatcher(None, whole, norm(word)).ratio() >= 0.75
            if alike and norm(word) != first and norm(word).startswith(first):
                return word

    runs = [" ".join(words[i : i + size]) for i in range(len(words) - size + 1)] or [term]
    if 1 < size < len(words):
        # First name and surname, without the names between them.
        runs.append(" ".join([*words[: size - 1], words[-1]]))

    best = max(runs, key=lambda r: difflib.SequenceMatcher(None, norm(heard), norm(r)).ratio())
    whole = difflib.SequenceMatcher(
        None, norm(heard).replace(" ", ""), norm(term).replace(" ", "")
    ).ratio()
    part = difflib.SequenceMatcher(
        None, norm(heard).replace(" ", ""), norm(best).replace(" ", "")
    ).ratio()
    return best if part > whole else term


def confirm_fixes(llm, meta, blocks, spellings):
    """Second opinion on each correction, because a wrong one spreads to the whole article."""
    pairs, people = {}, set()
    for s in spellings:
        term = _same_length(s.heard, s.correct.strip()) if s.correct.strip() else s.heard
        if is_mishearing(s.heard, term):
            pairs[s.heard, term] = s.identity
            if s.person:
                people.add((s.heard, term))

    accepted = _proofread(llm, meta, blocks, pairs)
    found = _other_forms(blocks, [pair for pair in accepted if pair in people])
    return accepted + _proofread(
        llm, meta, blocks, {p: who for p, who in found.items() if p not in pairs}
    )


def _proofread(llm, meta, blocks, pairs):
    accepted, listed = [], list(pairs.items())
    for start in range(0, len(listed), 12):
        batch = listed[start : start + 12]
        proposed = "\n\n".join(
            f'{i}. "{heard}" -> "{term}"\nWho or what it should be: {identity}\n'
            + "\n".join(f"EXCERPT: {e}" for e in _contexts(blocks, heard))
            for i, ((heard, term), identity) in enumerate(batch)
        )
        reply = llm.ask(agents.proofreader, f"{_about(meta)}\nPROPOSED CORRECTIONS:\n\n{proposed}")
        sure = {c.number for c in reply.checks if c.verdict == "misspelled"}
        accepted += [pair for i, (pair, _) in enumerate(batch) if i in sure]

    return accepted


def _other_forms(blocks, people):
    """Other places that name the same person.

    For example "Huell" alone after "William Huell", or "Huel", which nobody listed.
    """
    words = {w for b in blocks for w in re.findall(r"\b[^\W\d_]{4,}\b", b.text) if w[0].isupper()}
    right = {w for _, term in people for w in term.split()}
    found = {}
    for heard, term in people:
        surname, correct_surname = heard.split()[-1], term.split()[-1]
        if len(heard.split()) != len(term.split()) or norm(surname) == norm(correct_surname):
            continue

        for word in sorted(words - right):
            derived = norm(word).startswith(norm(correct_surname)) or (
                word.endswith("s")
                and not surname.endswith("s")
                and not correct_surname.endswith("s")
            )
            if (
                word == surname
                or not derived
                and (_alike(word, surname) or _alike(word, correct_surname))
            ):
                found.setdefault((word, correct_surname), f"{term}, also transcribed as {heard}")

    return found


def _excerpt(blocks, term):
    """The first mention, and the passage that uses the term most, where it is usually explained."""
    counts = [mentions(b.source, term) for b in blocks]
    first = next((i for i, c in enumerate(counts) if c), 0)
    densest = max(range(len(blocks)), key=lambda i: sum(counts[i : i + 2]))
    chosen = sorted({first, densest, min(densest + 1, len(blocks) - 1)})
    return " [...] ".join(blocks[i].source for i in chosen)


def define(llm, meta, blocks, terms, language, on_step, tag="", translate=True):
    """Glossary: explain each term in the output language, from the talk when it explains it."""

    def ask(batch):
        excerpts = "\n\n".join(
            f"TERM: {t['term']}\nEXCERPT: {_excerpt(blocks, t['term'])}" for t in batch
        )
        reply = llm.ask(
            agents.lexicographer, f"VIDEO TITLE: {meta['title']}\n\n{excerpts}", language
        ).entries
        named = {norm(e.term): e for e in reply}
        for i, t in enumerate(batch):
            entry = named.get(norm(t["term"]))
            if (
                entry is None
                and len(reply) == len(batch)
                and norm(reply[i].term) not in {norm(x["term"]) for x in batch}
            ):
                entry = reply[i]

            # A definition without a full stop was cut short.
            if entry and re.search(r"[.!?)]\s*[\"'\p{Pe}\p{Pi}\p{Pf}]*$", entry.definition.strip()):
                translated = entry.translated.strip() if translate else ""
                done[t["term"]] = t | {
                    "translated": translated or t["term"],
                    "definition": entry.definition.strip(),
                    "from_talk": entry.from_talk,
                }

    done = {}
    batches = [terms[i : i + 8] for i in range(0, len(terms), 8)]
    for batch in batches:
        ask(batch)
        if missing := [t for t in batch if t["term"] not in done]:
            ask(missing)

        on_step(1 / len(batches))

    # The speller only marks the foreign words: with so much else to do, it gets their accents
    # wrong.
    originals = original_spellings(llm, [e for e in done.values() if e["original"]])
    for entry in done.values():
        entry["original"] = originals.get(norm(entry["term"]), "")

    known = " ".join([source_text(blocks), *(e["translated"] for e in done.values())])
    typos = find_typos(llm, "\n".join(e["definition"] for e in done.values()), known, language, tag)
    for entry in done.values():
        entry["definition"] = fix_typos(entry["definition"], typos)

    return {
        "entries": [done[t["term"]] for t in terms if t["term"] in done],
        "undefined": [t["term"] for t in terms if t["term"] not in done],
    }


def original_spellings(llm, entries):
    """Words in their own alphabet.

    A neighbour in the list can mislead the model, so two orders have to agree.
    """
    if not entries:
        return {}

    lines = [f"TERM: {e['term']} ({e['definition']})" for e in entries]
    first, second = (
        {
            norm(w.term.strip()): _script(w.dictionary_form)
            for w in llm.ask(agents.philologist, "\n".join(order)).words
        }
        for order in (lines, lines[::-1])
    )
    return {term: word for term, word in first.items() if second.get(term) == word}


def cut(llm, meta, blocks):
    """Section ranges [first, end) over the blocks. They cover the whole talk."""
    chapters = [c["start"] for c in meta["chapters"]]
    if len(chapters) >= 3:
        starts = [
            min(range(len(blocks)), key=lambda i: abs(blocks[i].start - at)) for at in chapters
        ]
    else:
        every = -(-len(blocks) // 200)
        preview = min(40, 7000 // -(-len(blocks) // every))
        listed = "\n".join(
            f"{i}. {' '.join(b.text.split()[:preview])[: preview * 8]}"
            for i, b in enumerate(blocks)
            if i % every == 0
        )
        wanted = max(1, round(sum(b.words for b in blocks) / 900))
        starts = llm.ask(
            agents.divider,
            f"{_about(meta)}\n"
            f"PARAGRAPHS OF THE TRANSCRIPT (number, first words):\n{listed}\n\n"
            f"Divide the talk into about {wanted} sections. A section must hold one subject from"
            " its beginning to its end.",
        ).starts

    return even_out(starts, blocks)


def even_out(starts, blocks):
    """Ranges from proposed starts: no gap, no overlap, nothing too short and nothing too long."""
    edges = sorted({0, len(blocks), *(s for s in starts if 0 < s < len(blocks))})
    merged = [0]
    for edge in edges[1:]:
        if edge == len(blocks) or sum(b.words for b in blocks[merged[-1] : edge]) >= MIN_SECTION:
            merged.append(edge)

    if len(merged) > 2 and sum(b.words for b in blocks[merged[-2] :]) < MIN_SECTION:
        del merged[-2]

    ranges = []
    for first, end in zip(merged, merged[1:]):
        for part in group(blocks[first:end], MAX_SECTION):
            ranges.append([first, first + len(part)])
            first += len(part)

    return ranges


def _lead_in(before):
    """The end of the previous section.

    Without it, "it" or "they" at the start of a section mean nothing.
    """
    if not before:
        return ""

    return (
        'END OF THE PREVIOUS PART, already covered. Use it only to know what words such as "it"'
        f' and "they" refer to:\n{before[-1].text}\n\n'
    )


def headline(llm, meta, sections, language):
    named = "\n".join(c["what"] for s in sections for c in s["left_out"] if "greet" in c["reason"])
    listed = "\n\n".join(
        f"{s['title']}\n- " + "\n- ".join(n["text"] for n in s["notes"][:8]) for s in sections[:30]
    )
    reply = llm.ask(
        agents.headliner,
        f"{_about(meta)}\nGREETINGS IN THE TALK, which may name the speaker:\n{named}\n\n"
        f"SECTIONS OF THE ARTICLE:\n{listed}",
        language,
    )
    return {
        "title": reply.title.strip() or meta["title"],
        "subtitle": reply.subtitle.strip(),
        "speaker": reply.speaker.strip(),
    }


def _term_table(glossary, text):
    rows = [
        f"- {g['term']}: {g['translated']}, or its adjective or plural"
        + (f" ({g['original']})" if g["original"] else "")
        for g in glossary
        if mentions(text, g["term"])
    ]
    return "\n".join(rows) or "(none)"


def localize(text, glossary):
    """Translate names left in the language of the talk, drop the italics of translated words."""
    for g in glossary:
        term, translated = g["term"], g["translated"]
        if norm(term) == norm(translated) or g["original"]:
            continue

        if term[:1].isupper():
            text = re.sub(rf"(?<!\w){re.escape(term)}(?!\w)", lambda _: translated, text)

        text = re.sub(
            rf"(?<!\*)\*({re.escape(translated)})\*(?!\*)", r"\1", text, flags=re.IGNORECASE
        )

    return text


def _without_title(text, title):
    match = re.match(r"\s*(#+) *(.*)\n+", text)
    # A single subheading at the top divides nothing, it only says the title in other words.
    alone = len(re.findall(r"^#+ ", text, re.MULTILINE)) == 1
    first, _, rest = text.strip().partition("\n")
    if rest and not re.search(r"[.!?:\]]\s*$", first) and len(first.split()) < 20 and not match:
        return rest.strip()

    same = match and difflib.SequenceMatcher(None, norm(match[2]), norm(title)).ratio() > 0.7
    return text[match.end() :] if match and (alone or same or len(match[1]) < 3) else text


def _find(text, passage):
    """Locate a quoted passage even if the model dropped italics, a time mark or a curly quote."""
    if text.count(passage) == 1:
        return text.index(passage), text.index(passage) + len(passage)

    words = re.findall(r"\w+", re.sub(r"\[[\d:]+\]", " ", passage))
    if len(words) < 3:
        return None

    pattern = r"(?:\W|\[[\d:]+\])+".join(map(re.escape, words))
    found = list(re.finditer(rf"[*_\"'\u201c]*{pattern}[*_\"'\u201d]*[.!?]?", text))
    return found[0].span() if len(found) == 1 else None


def check_facts(llm, text, blocks, before, glossary, language, connections=""):
    """Correct what the source does not support.

    Returns the text, the reasons of the corrections and the passages left uncorrected.
    """
    source = source_text(blocks)
    known = [w for g in glossary for w in (g["term"], g["translated"], g["original"])]
    suspects = unsupported(text, f"{source} {connections}", known)
    hint = (
        "\nA program found these words in the article but not in the transcript, check them first:"
        f" {', '.join(suspects)}\n"
        if suspects
        else ""
    )
    allowed = (
        "\nCONNECTIONS that an editor already checked. The article may make them, and name what"
        f" earlier sections say:\n{connections}\n"
        if connections
        else ""
    )
    reply = llm.ask(
        agents.fact_checker,
        f"{_lead_in(before)}TRANSCRIPT:\n{source}\n{allowed}\nARTICLE:\n{text}\n{hint}",
        language,
    )
    reasons, unfixed = [], []
    for problem in reply.problems:
        passage, new = problem.passage.strip(), problem.replacement.strip()
        if not passage or norm(passage) == norm(new):
            continue

        if span := _find(text, passage):
            text = text[: span[0]] + new + text[span[1] :]
            reasons.append(problem.reason.strip())
        else:
            unfixed.append(passage)

    return text, reasons, unfixed


def find_typos(llm, text, known, language, tag):
    """Corrections for the words that the writer misspelled or invented."""
    words = misspelled(text, known, tag)
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    found = {}
    for start in range(0, len(words), 12):
        batch = words[start : start + 12]
        listed = "\n\n".join(
            f"WORD: {w}\nSENTENCE: {next((s for s in sentences if w in s), '')}" for w in batch
        )
        for typo in llm.ask(agents.copy_editor, listed, language).typos:
            word, right = typo.word.strip(), typo.correct.strip()
            close = difflib.SequenceMatcher(None, word, right).ratio() > 0.5
            if (
                word in batch
                and right
                and right != word
                and close
                and not misspelled(right, "", tag)
            ):
                found[word] = right

    return found


def fix_typos(text, typos):
    for word, right in typos.items():
        text = re.sub(rf"\b{re.escape(word)}\b", lambda _: right, text)

    return text


def fix_grammar(llm, text, language):
    """Correct slips such as a wrong agreement, one sentence at a time.

    A correction may touch a few words. Anything larger could change what the sentence says.
    """
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if count_words(s) > 3]
    changes = []
    for start in range(0, len(sentences), 12):
        batch = sentences[start : start + 12]
        listed = "\n\n".join(f"SENTENCE {i}: {s}" for i, s in enumerate(batch))
        for slip in llm.ask(agents.grammarian, listed, language).slips:
            wrong, right = slip.wrong.strip(), slip.right.strip()
            if slip.number not in range(len(batch)) or not wrong or not right or wrong == right:
                continue

            sentence = batch[slip.number]
            size = max(count_words(wrong), count_words(right))
            same_marks = re.findall(r"[\d\[\]\u00a7*]", wrong) == re.findall(
                r"[\d\[\]\u00a7*]", right
            )
            if (
                sentence.count(wrong) == 1
                and size <= 6
                and same_marks
                and text.count(sentence) == 1
            ):
                fixed = sentence.replace(wrong, right)
                text = text.replace(sentence, fixed)
                batch[slip.number] = fixed
                changes.append((wrong, right))

    return text, changes


def summarize(llm, title, sections, language, tag=""):
    limit = 36000 // len(sections)

    def shorten(text):
        return (
            text
            if len(text) <= limit
            else f"{text[: limit * 2 // 3]}\n[...]\n{text[-limit // 3 :]}"
        )

    body = "\n\n".join(
        f"## {s['title']}\n{shorten(re.sub(r' ?\(\u00a7\d+\)', '', s['markdown']))}"
        for s in sections
    )
    abstract = llm.ask(agents.summarizer, f"ARTICLE: {title}\n\n{body}", language)
    return fix_typos(abstract, find_typos(llm, abstract, body, language, tag))


def _seen_too(text, seen):
    """The share of the words that the system text recognition, which misreads letters, saw too."""
    words = set(re.findall(r"\w{3,}", norm(text)))
    known = re.findall(r"\w{2,}", norm(" ".join(seen)))
    found = [w for w in words if difflib.get_close_matches(w, known, 1, 0.75)]
    share = len(found) / len(words) if words else 0
    # In a long text the odd word is a slip of the system.
    return 1 if len(words) >= 20 and share >= 0.95 else share


def _letters(text):
    return "".join(unicodedata.normalize("NFC", text).split())


def read_screen(llm, encode, seen):
    """What one frame shows, or None when it holds nothing for the reader.

    `encode` gives the picture at a size, `seen` is the text that the system recognized in it. The
    model copies modern printed alphabets well, but it makes up a text when it meets handwriting or
    an ancient script, and says that it is sure. So only typed text counts, and two readings have to
    agree, unless the system saw every word too.
    """

    def look(side):
        try:
            screen = llm.ask(
                agents.screen_reader, "Report this frame.", image=encode(side), attempts=1
            )
        except NoUsableReply:
            # Before a page of handwriting it can go on inventing until the limit.
            return llm.ask(agents.screen_viewer, "Report this frame.", image=encode(side)), []

        texts = [
            {"text": " ".join(p.text.split()), "language": p.language}
            for p in screen.passages
            if p.text.strip() and p.place != "on another object"
        ]
        return screen, texts

    screen, texts = look(1280)
    if screen.role != "subject" or norm(screen.added).strip(" .") in ("", "nothing"):
        return None

    # A caption that fades in is read as another name, so half of the words is not enough.
    shares = {t["text"]: _seen_too(t["text"], seen) for t in texts if is_latin(t["text"])}
    if any(shares.get(t["text"], 0.5) not in (0, 1) for t in texts):
        again = {_letters(t["text"]) for t in look(1024)[1]}
    else:
        again = set()

    def sure(text):
        if shares.get(text) == 1:
            return True

        return is_readable_script(text) and shares.get(text, 1) >= 0.5 and _letters(text) in again

    return {
        "shows": screen.added.strip(),
        "box": screen.box,
        "texts": [t for t in texts if sure(t["text"])],
    }


def caption(llm, scenes, blocks, language, on_step):
    """Caption each picture and translate its texts. Jokes are dropped, with their picture."""

    def ask(batch):
        listed = []
        for i, scene in enumerate(batch):
            speech = max(
                (b for b in blocks if b.start <= scene["at"]),
                key=lambda b: b.start,
                default=blocks[0],
            ).text
            texts = "\n".join(
                f"TEXT {n} ({t['language']}): {t['text']}" for n, t in enumerate(scene["texts"], 1)
            )
            listed.append(f"PICTURE {i}: {scene['shows']}\n{texts}\nSPEECH: {speech}")

        reply = llm.ask(
            agents.picture_editor,
            f"LANGUAGE is {language}.\n\n" + "\n\n".join(listed),
            language,
        )
        for picture in reply.pictures:
            if 0 <= picture.number < len(batch):
                scene = batch[picture.number]
                numbers = [t.number for t in picture.texts]
                if numbers == list(range(1, len(scene["texts"]) + 1)):
                    given[scene["at"]] = picture

    given = {}
    for start in range(0, len(scenes), 5):
        batch = scenes[start : start + 5]
        ask(batch)
        # One by one for those that came back without all their texts.
        for scene in batch:
            if scene["at"] not in given:
                ask([scene])

        on_step(len(batch) / len(scenes))

    return [
        edited
        for scene in scenes
        if scene["at"] in given and (edited := _edited(scene, given[scene["at"]]))
    ]


def _edited(scene, given):
    texts = []
    for text, note in zip(scene["texts"], given.texts):
        if note.nature == "joke":
            continue

        translation = " ".join(note.translation.split())
        long_enough = count_words(text["text"]) >= (8 if is_latin(text["text"]) else 2)
        texts.append(
            text
            | {
                "translation": "" if norm(translation) == norm(text["text"]) else translation,
                "printed": note.nature == "words of a source" and long_enough,
            }
        )

    if scene["texts"] and not texts:
        return None

    return scene | {"texts": texts, "caption": given.caption.strip()}
