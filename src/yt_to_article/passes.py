"""Write a section in several passes, each with one job.

A model that rewrites its own text loses details and gains certainties, so every pass is compared
with the notes of the talk, and a version that lost something is thrown away.
"""

import regex as re

from . import agents
from .article import (
    _lead_in,
    _term_table,
    _without_title,
    check_facts,
    find_typos,
    fix_grammar,
    fix_typos,
    localize,
)
from .llm import NoUsableReply
from .transcript import clock, count_words, group, source_text, tidy_times, without_labels

PASSES = ("draft", "order", "connections", "clarity")
PART_WORDS = 350
LONG_PARAGRAPH = 130
SHORT_PARAGRAPH = 45
LONG_SENTENCE = 40
EARLIER_WORDS = 9000


def untangle(llm, blocks):
    """The claims of the long sentences: read in pieces, they can turn into their opposite."""
    sentences = [
        s
        for b in blocks
        for s in re.split(r"(?<=[.!?])\s+", b.text)
        if count_words(s) >= LONG_SENTENCE
    ]
    if not sentences:
        return ""

    listed = "\n\n".join(f"SENTENCE {i}: {s}" for i, s in enumerate(sentences))
    claims = [s.claim.strip() for s in llm.ask(agents.untangler, listed).sentences]
    return "LONG SENTENCES\n" + "\n".join(f"- {c}" for c in claims if c) + "\n\n"


def take_notes(llm, blocks, before):
    """Everything that is said, as {"notes": [{"at", "text"}], "left_out": [...]}.

    Each paragraph gives a note or a reason to leave it out. One that gives neither, even when asked
    again, becomes a note as it is.
    """
    notes, left_out = [], []

    def ask(part, previous):
        times = {clock(b.start): b.start for b in part}
        reply = llm.ask(
            agents.note_taker,
            f"{_lead_in(previous)}{untangle(llm, part)}TRANSCRIPT PART:\n{source_text(part)}",
        )
        for note in reply.notes:
            at = times.get(note.at.strip("[] "), part[0].start)
            if note.statement.strip():
                notes.append({"at": at, "text": note.statement.strip()})

        for cut in reply.left_out:
            at = times.get(cut.at.strip("[] "), part[0].start)
            left_out.append({"at": at, "what": cut.what.strip(), "reason": cut.reason})

    def silent(part):
        covered = {n["at"] for n in notes} | {c["at"] for c in left_out}
        return [b for b in part if b.start not in covered]

    def audit(part):
        times = {clock(b.start): b.start for b in part}
        listed = "\n".join(f"- {n['text']}" for n in notes if n["at"] in times.values())
        reply = llm.ask(
            agents.note_auditor, f"TRANSCRIPT PART:\n{source_text(part)}\n\nNOTES:\n{listed}"
        )
        notes.extend(
            {"at": times.get(n.at.strip("[] "), part[0].start), "text": n.statement.strip()}
            for n in reply.missed
            if n.statement.strip()
        )

    for part in group(blocks, PART_WORDS):
        ask(part, before)
        audit(part)
        before = part

    if missed := silent(blocks):
        ask(missed, [])
        notes += [{"at": b.start, "text": b.text} for b in silent(missed)]

    return {
        "notes": sorted(notes, key=lambda n: n["at"]),
        "left_out": sorted(left_out, key=lambda c: c["at"]),
    }


def name_section(llm, notes, earlier, glossary, language):
    listed = "\n".join(f"- {n['text']}" for n in notes)
    title = llm.ask(
        agents.titler,
        f"TITLES OF THE EARLIER SECTIONS: {'; '.join(earlier) or '(none)'}\n\n"
        f"TERMS:\n{_term_table(glossary, listed)}\n\nNOTES:\n{listed}",
        language,
    ).title
    return title.strip()


def _earlier_notes(sections):
    """The notes of the earlier sections, thinned out evenly when a long talk has too many."""
    listed = [(i, n["text"]) for i, s in enumerate(sections, 1) for n in s["notes"]]
    words = sum(count_words(text) for _, text in listed)
    every = -(-words // EARLIER_WORDS) or 1
    return listed[::every]


def connect(llm, sections, index):
    """Connections between the ideas of a section, and back to earlier ones.

    Returns those that a second agent accepts, and how many were proposed.
    """
    earlier = _earlier_notes(sections[:index])
    new = [(index + 1, n["text"]) for n in sections[index]["notes"]]
    listed = [*earlier, *new]

    def lines(first, end):
        return "\n".join(f"{i}. (\u00a7{listed[i][0]}) {listed[i][1]}" for i in range(first, end))

    reply = llm.ask(
        agents.connector,
        f"EARLIER NOTES:\n{lines(0, len(earlier)) or '(none)'}\n\n"
        f"NEW NOTES:\n{lines(len(earlier), len(listed))}",
    )
    proposed = [
        c
        for c in reply.connections
        if len(earlier) <= c.number < len(listed)
        and 0 <= c.other < len(listed)
        and c.other != c.number
    ][:12]
    if not proposed:
        return [], 0

    described = "\n\n".join(
        f"CONNECTION {i}\nNOTE: {listed[c.number][1]}\nIS {c.relation.upper()} OF:"
        f" {listed[c.other][1]}\nEXPLANATION: {c.explanation}"
        for i, c in enumerate(proposed)
    )
    verdicts = {c.number: c.verdict for c in llm.ask(agents.connection_checker, described).checks}
    accepted = []
    for i, c in enumerate(proposed):
        if verdicts.get(i) in ("the speaker says it", "follows from the notes"):
            section = listed[c.other][0]
            accepted.append(
                {
                    "explanation": c.explanation.strip(),
                    "notes": [listed[c.number][1], listed[c.other][1]],
                    "said": verdicts[i] == "the speaker says it",
                    "section": section if section <= index else 0,
                }
            )

    return accepted, len(proposed)


def _describe(connections):
    return "\n".join(
        f"- {'SAID' if c['said'] else 'DERIVED'}"
        f"{', other end in (\u00a7' + str(c['section']) + ')' if c['section'] else ''}:"
        f" {c['explanation']} (notes: {' / '.join(c['notes'])})"
        for c in connections
    )


def lost_notes(llm, text, notes):
    """The notes that a text does not carry in full, as [(index, what is lost)]."""
    lost = []
    for start in range(0, len(notes), 12):
        batch = notes[start : start + 12]
        listed = "\n".join(f"NOTE {i}: {n['text']}" for i, n in enumerate(batch))
        checks = llm.ask(agents.coverage_checker, f"ARTICLE:\n{text}\n\n{listed}").checks
        found = {c.number: c for c in checks}
        for i in range(len(batch)):
            check = found.get(i)
            if check and check.verdict != "complete" and (check.lost.strip() or not check.where):
                lost.append((start + i, check.lost.strip() or batch[i]["text"]))

    return lost


def added_claims(llm, text, notes, earlier, source=""):
    """The sentences that say more than the notes and the source, as [(sentence, what is added)]."""
    plain = re.sub(r"\s*(?:\[[\d:]+\]|\(\u00a7\d+\))", "", text)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", plain) if count_words(s) > 3]
    listed = "\n".join(f"{i}. {note}" for i, note in enumerate([*notes, *earlier]))
    found = []
    for start in range(0, len(sentences), 10):
        batch = sentences[start : start + 10]
        numbered = "\n".join(f"SENTENCE {i}: {s}" for i, s in enumerate(batch))
        reply = llm.ask(
            agents.origin_checker, f"TRANSCRIPT:\n{source}\n\nNOTES:\n{listed}\n\n{numbered}"
        )
        found += [
            (batch[o.number], o.beyond.strip())
            for o in reply.sentences
            if o.number in range(len(batch))
            and o.verdict in ("goes beyond", "contradicts")
            and o.beyond.strip()
        ]

    return found


def split_paragraphs(llm, text):
    """Break long paragraphs where the subject turns. Only the breaks change, never a word."""
    done = []
    for paragraph in text.split("\n\n"):
        # A dot after a single letter belongs to an abbreviation, as in "a.C. Next".
        sentences = re.split(r"(?<=[.!?])(?<!\b\p{L}\.)\s+(?=[\p{Lu}*\"])", paragraph)
        if (
            count_words(paragraph) < LONG_PARAGRAPH
            or len(sentences) < 4
            or re.match(r"[#>|*+-] |\d+\. ", paragraph)
        ):
            done.append(paragraph)
            continue

        listed = "\n".join(f"{i}. {s}" for i, s in enumerate(sentences))
        starts = llm.ask(agents.paragrapher, listed).starts
        first = 0
        for start in sorted(set(starts)):
            before, after = " ".join(sentences[first:start]), " ".join(sentences[start:])
            if min(count_words(before), count_words(after)) >= SHORT_PARAGRAPH:
                done.append(before)
                first = start

        done.append(" ".join(sentences[first:]))

    return "\n\n".join(done)


class Section:
    """One section on its way from draft to final text."""

    def __init__(self, llm, outline, sections, index, blocks, glossary, language, tag):
        self.llm, self.language, self.tag, self.glossary = llm, language, tag, glossary
        self.index, self.notes = index, sections[index]["notes"]
        self.title, self.speaker = sections[index]["title"], outline["speaker"]
        first, end = sections[index]["first"], sections[index]["end"]
        self.blocks, self.before = blocks[first:end], blocks[:first]
        self.sections = sections
        earlier = "; ".join(f"\u00a7{i} {s['title']}" for i, s in enumerate(sections[:index], 1))
        self.head = (
            f"ARTICLE: {outline['title']}\nPERSON WHO SPEAKS: {outline['speaker'] or 'not named, say the author'}\nEARLIER SECTIONS: {earlier or '(none)'}\n"
            f"THIS SECTION: {self.title}\n\n"
            f"TERMS:\n{_term_table(glossary, source_text(self.blocks))}\n\n"
        )

    def advance(self, number, state):
        """Run pass `number`, counted from 1, on the state that the one before it returned."""
        name = PASSES[number - 1] if number <= len(PASSES) else "critic"
        state = state or {"text": "", "lost": [], "connections": [], "done": False}
        try:
            return getattr(self, f"_{name}")(state | {"log": [], "name": name})
        except NoUsableReply:
            if not state["text"]:
                raise

            return state | {"log": ["no usable answer, kept the version before"], "name": name}

    def _notes(self, notes):
        return "\n".join(f"- [{clock(n['at'])}] {n['text']}" for n in notes)

    def _source(self):
        return f"NOTES:\n{self._notes(self.notes)}\n\n"

    def _clean(self, text):
        text = without_labels(_without_title(text, self.title))
        # The writer likes dashes, whatever its instructions say.
        text = re.sub(
            r" [\u2013\u2014] ([^\u2013\u2014\n.]+?) [\u2013\u2014](?=[ ,.;])", r" (\1)", text
        )
        text = re.sub(r" [\u2013\u2014] ", ", ", text)
        # Only marks of earlier sections lead somewhere.
        text = re.sub(
            r" ?\(?\u00a7 ?(\d+)\)?",
            lambda m: f" (\u00a7{m[1]})" if 0 < int(m[1]) <= self.index else "",
            text,
        )
        return tidy_times(localize(text, self.glossary), self.blocks)

    def _revise(self, text, wrong):
        return self._clean(
            self.llm.ask(
                agents.reviser,
                f"{self.head}{self._source()}CURRENT TEXT:\n{text}\n\nWHAT IS WRONG:\n{wrong}",
                self.language,
            )
        )

    def _draft(self, state):
        parts = []
        for part in group(self.blocks, PART_WORDS):
            times = {b.start for b in part}
            so_far = parts[-1].split("\n\n")[-1] if parts else ""
            parts.append(
                self._clean(
                    self.llm.ask(
                        agents.writer,
                        f"{self.head}"
                        + (f"THE TEXT SO FAR ENDS WITH:\n{so_far}\n\n" if so_far else "")
                        + f"TRANSCRIPT OF THIS PART:\n{source_text(part)}\n\n"
                        f"NOTES OF THIS PART:\n"
                        f"{self._notes([n for n in self.notes if n['at'] in times])}\n\n"
                        "Write only this part.",
                        self.language,
                    )
                )
            )

        return self._settle(state, "\n\n".join(parts), rounds=3)

    def _rewrite(self, state, agent, extra=""):
        text = self.llm.ask(
            agent,
            f"{self.head}{self._source()}{extra}CURRENT TEXT:\n{state['text']}",
            self.language,
        )
        return self._settle(state, self._clean(text))

    def _order(self, state):
        thread = self.llm.ask(
            agents.thinker,
            f"{self.head}NOTES:\n"
            + "\n".join(f"{i}. {n['text']}" for i, n in enumerate(self.notes)),
        )
        placed, paragraphs = set(), []
        for step in thread.steps:
            own = [n for n in dict.fromkeys(step.notes) if n in range(len(self.notes))]
            own = [n for n in own if n not in placed]
            placed.update(own)
            paragraphs.append(f"{step.job}\n{self._notes([self.notes[n] for n in own])}")

        if rest := [n for i, n in enumerate(self.notes) if i not in placed]:
            paragraphs.append(f"Where they fit best:\n{self._notes(rest)}")

        state["plan"] = (
            f"PLAN\nQuestion: {thread.question}\nArgument: {thread.argument}\nHard parts:\n"
            + "\n".join(f"- {part}" for part in thread.hard_parts)
            + "\n\n"
            + "\n\n".join(f"PARAGRAPH {i}: {p}" for i, p in enumerate(paragraphs, 1))
            + "\n\n"
        )
        state["log"].append(f"thread: {thread.question}")
        return self._rewrite(state, agents.organizer, state["plan"])

    def _connections(self, state):
        accepted, proposed = connect(self.llm, self.sections, self.index)
        state["log"].append(f"{proposed} connections proposed, {len(accepted)} accepted")
        if not accepted:
            return state

        state["log"] += [
            f"{'said' if c['said'] else 'derived'}: {c['explanation']}" for c in accepted
        ]
        state["connections"] = accepted
        return self._rewrite(state, agents.weaver, f"CONNECTIONS:\n{_describe(accepted)}\n\n")

    def _clarity(self, state):
        # Without the current text: the model would copy its stiff sentences.
        links = _describe(state["connections"]) or "(none)"
        plan = state.get("plan") or self._source()
        text = self.llm.ask(
            agents.teacher,
            f"{self.head}{plan}CONNECTIONS:\n{links}\n\nWrite the section.",
            self.language,
        )
        return self._settle(state, self._clean(text), rounds=3)

    def _critic(self, state):
        reply = self.llm.ask(
            agents.critic, f"{self.head}{self._source()}ARTICLE:\n{state['text']}", self.language
        )
        serious = [c for c in reply.complaints if c.weight != "matter of taste"]
        if not serious:
            state["log"].append("no complaints left")
            return state | {"done": True}

        state["log"] += [c.problem.strip() for c in serious]
        wrong = "\n".join(f'- "{c.passage}": {c.problem} {c.advice}' for c in serious)
        text = self._revise(state["text"], wrong)
        # A link that the critic had removed must not be put back.
        state["connections"] = [
            c for c in state["connections"] if not c["section"] or f"(\u00a7{c['section']})" in text
        ]
        return self._settle(state, text)

    def _settle(self, state, text, rounds=2):
        """Repair a new version, and keep it only if it carries as much as the one before."""
        connections = _describe(state["connections"]) + (
            f"\n- The person who speaks is {self.speaker}." if self.speaker else ""
        )
        text, reasons, unfixed = check_facts(
            self.llm,
            text,
            self.blocks,
            self.before,
            self.glossary,
            self.language,
            connections,
        )
        state["log"] += [f"corrected: {reason}" for reason in reasons]
        text = self._clean(text)
        unlinked = [
            c
            for c in state["connections"]
            if (mark := f"(\u00a7{c['section']})") in state["text"] and mark not in text
        ]
        wrong = [
            f'- Put this connection back, followed by the mark "(\u00a7{c["section"]})":'
            f" {c['explanation']}"
            for c in unlinked
        ]
        allowed = [c["explanation"] for c in state["connections"]]
        if self.speaker:
            allowed.append(f"The person who speaks is {self.speaker}.")

        earlier = [note for _, note in _earlier_notes(self.sections[: self.index])]
        added = added_claims(
            self.llm,
            text,
            [n["text"] for n in self.notes] + allowed,
            earlier[-150:],
            source_text(self.blocks),
        )
        state["log"] += [f"took out: {what}" for _, what in added]
        wrong += [
            f'- "{sentence}" says something that the talk does not: {what}. Take that out and keep'
            " the rest."
            for sentence, what in added
        ]
        if wrong:
            text = self._revise(text, "\n".join(wrong))

        lost = lost_notes(self.llm, text, self.notes)
        for _ in range(rounds):
            if not lost:
                break

            wrong = "\n".join(
                f"- Missing: {what}\n  The full note: {self.notes[i]['text']}" for i, what in lost
            )
            repaired = self._revise(text, wrong)
            still = lost_notes(self.llm, repaired, self.notes)
            if len(still) >= len(lost):
                break

            state["log"].append(f"put back {len(lost) - len(still)} lost points")
            text, lost = repaired, still

        if state["text"] and len(lost) > len(state["lost"]):
            state["log"].append(f"would lose {len(lost)} points, kept the version before")
            return state

        return state | {"text": text, "lost": lost, "unfixed": unfixed}

    def finish(self, state):
        """The last corrections, which no longer change what the text says."""
        source = f"{source_text(self.blocks)} {self._notes(self.notes)}"
        known = " ".join(w for g in self.glossary for w in (g["term"], g["translated"]))
        text = state["text"]
        text = fix_typos(
            text, find_typos(self.llm, text, f"{source} {known}", self.language, self.tag)
        )
        text, _ = fix_grammar(self.llm, text, self.language)
        return split_paragraphs(self.llm, text)

    def interpret(self):
        """The model's own reading, for a box apart from the article."""
        listed = "\n".join(f"{i}. {n['text']}" for i, n in enumerate(self.notes))
        reply = self.llm.ask(
            agents.interpreter, f"SECTION: {self.title}\n\nNOTES:\n{listed}", self.language
        )
        return [
            {"text": r.idea.strip(), "at": sorted({self.notes[i]["at"] for i in used})}
            for r in reply.readings[:2]
            if len(used := {i for i in r.based_on if 0 <= i < len(self.notes)}) > 1
        ]
