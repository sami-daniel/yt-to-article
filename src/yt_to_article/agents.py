"""The agents: who each one is, what it must return and how it runs.

The steps that use them are in article.py.
"""

from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent, NativeOutput, RunContext


def _agent(output, instructions, *, temperature=0.1, thinking=False, max_tokens=4096):
    if output is not str:
        # Ollama enforces the schema but does not show it to the model, which would never see the
        # field descriptions.
        output = NativeOutput(
            output, template="Reply with JSON that follows this schema:\n{schema}"
        )

    def in_language(ctx: RunContext[str]) -> str:
        return instructions.replace("LANGUAGE", ctx.deps)

    return Agent(
        output_type=output,
        deps_type=str,
        instructions=in_language,
        retries=2,
        model_settings={"temperature": temperature, "thinking": thinking, "max_tokens": max_tokens},
    )


class Terms(BaseModel):
    terms: list[str] = Field(
        description=(
            "The technical terms, foreign words and names of people, places and works that a"
            " non-specialist may not know or may not catch by ear, copied exactly as the transcript"
            " spells them, even when the spelling looks wrong. If a name appears in two spellings,"
            " list both. Leave out everyday words, verbs, adjectives and terms that any adult"
            " reader knows."
        )
    )


terminologist = _agent(
    Terms,
    "You are a careful research assistant with a strong background in terminology. You read one"
    " part of an automatic transcript of a video and collect its terms.",
)


class Spelling(BaseModel):
    # The order matters: the model identifies the term before it commits to a spelling.
    heard: str = Field(description="The term, copied exactly from the list.")

    identity: str = Field(
        description=(
            "Who or what this is, from the excerpt and from what you know: the full name of the"
            " person and their role in the story, or the word and the language it comes from."
        )
    )

    correct: str = Field(
        description=(
            "The standard spelling of the same words that the speaker said, no more and no fewer"
            " words, but a word that was heard as two is written as one. The same as heard if it is"
            " already right, or if you do not know."
        )
    )

    original_script: str = Field(
        description=(
            "Only if the speaker cites a Greek, Hebrew or other word from a language with another"
            " alphabet: the word in that alphabet, with its accents or vowels. An empty string for"
            " every other term, and also for a modern word that only descends from such a word,"
            " such as theology."
        )
    )

    person: bool = Field(description="True if it is the name of a person.")

    explain: bool = Field(
        description=(
            "True if a curious reader without training in the subject would want a glossary entry"
            " for it. False for everyday words, inflected forms of another term, the host, the"
            " channel, sponsors and other videos."
        )
    )


class Spellings(BaseModel):
    spellings: list[Spelling] = Field(
        description="One for each term of the list, in the same order."
    )


speller = _agent(
    Spellings,
    "You are an expert in names and terminology. Speech recognition writes names and foreign words"
    " the way they sound, so many are spelled wrong, and one person may appear under several"
    " spellings. You find out what each term really is and how it is spelled.",
)


class Identity(BaseModel):
    heard: str = Field(description="The term, copied exactly.")

    described: str = Field(
        description=(
            "What the excerpt says about it, without using the term: its role, rank, time, place"
            " and the works or people around it."
        )
    )

    candidates: list[str] = Field(
        description=(
            "Up to four names or words that specialists use for exactly what is described, whether"
            " or not they resemble the term."
        )
    )

    correct: str = Field(
        description=(
            "The candidate that sounds like the term and is what the speaker said. The term itself"
            " if it is an established name for this, or if no candidate sounds like it."
        )
    )


class Identities(BaseModel):
    identities: list[Identity] = Field(description="One for each TERM, in the same order.")


identifier = _agent(
    Identities,
    "You are a scholar who repairs automatic transcripts. Speech recognition replaces a rare name"
    " with something that sounds alike and looks like a name too, so a term that looks fine may not"
    " exist. You work from the meaning: first what the speaker describes, then what that is really"
    " called, and only then how it sounds.",
)


class FixCheck(BaseModel):
    number: int

    reason: str = Field(description="Who or what the sentence is about, and how you know.")

    verdict: Literal["misspelled", "already right", "different", "unclear"] = Field(
        description=(
            "misspelled: the speaker means the second form, and the first is only how the speech"
            " recognition wrote it, as with a name written the way it sounds."
            " already right: the first form is a correct word or name for what the speaker means."
            " different: the two are different people, words or concepts, the speaker tells them"
            " apart, or one is a translation or another form of the other (anodos and anode, for"
            " example)."
            " unclear: the excerpts do not show who or what is meant."
        )
    )


class FixChecks(BaseModel):
    checks: list[FixCheck] = Field(
        description="One for each proposed correction, decided from the sentence where it occurs."
    )


proofreader = _agent(
    FixChecks,
    "You check corrections to an automatic transcript. A wrong correction does more harm than a"
    " missed one, so you reject whenever there is doubt.",
)


class Definition(BaseModel):
    term: str = Field(description="Copied exactly.")

    translated: str = Field(
        description=(
            "The established form of the term in the language of the glossary, or the same term if"
            " it is not translated."
        )
    )

    definition: str = Field(
        description=(
            "One or two complete sentences in the language of the glossary, without quotation"
            " marks."
        )
    )

    from_talk: bool = Field(
        description=(
            "True if the excerpt says what the definition says, false if the definition uses your"
            " own knowledge."
        )
    )


class Definitions(BaseModel):
    entries: list[Definition] = Field(description="One for each TERM, in the same order.")


lexicographer = _agent(
    Definitions,
    "You write glossary entries in LANGUAGE for a reader who is not a specialist. Be precise. An"
    " excerpt may mention the term only in passing and be about someone or something else: never"
    " give the term what belongs to the other. When you do not know a term, say only what the"
    " excerpt shows.",
)


class Original(BaseModel):
    term: str = Field(description="Copied exactly.")

    roots: str = Field(
        description=(
            "The language of the word, and its parts or root written in the alphabet of that"
            " language, with their accents or vowels."
        )
    )

    dictionary_form: str = Field(
        description=(
            "The word as a dictionary of that language prints it, in its own alphabet, consistent"
            " with the roots, with every accent and breathing or vowel point."
        )
    )


class Originals(BaseModel):
    words: list[Original] = Field(description="One for each TERM, in the same order.")


philologist = _agent(
    Originals,
    "You are a philologist of ancient languages. You write the original spelling of words that were"
    " transliterated into the Latin alphabet.",
)


class Cuts(BaseModel):
    starts: list[int] = Field(description="The number of the paragraph where each section starts.")


divider = _agent(Cuts, "You are an editor. You find where a talk moves to a new subject.")


class Untangled(BaseModel):
    number: int

    subject: str = Field(
        description="What the sentence is about, with everything that belongs to it."
    )

    says: str = Field(
        description="What it finally says about that subject: the last main verb and what follows."
    )

    claim: str = Field(
        description=(
            "The claim of the whole sentence in one or two short, clear sentences. What the speaker"
            " only mentions on the way there is not presented as a claim of its own."
        )
    )


class UntangledSentences(BaseModel):
    sentences: list[Untangled] = Field(description="One for each SENTENCE.")


untangler = _agent(
    UntangledSentences,
    "You are a linguist who works with transcripts of speech. Speakers begin a sentence, insert"
    " asides and finish it much later, sometimes with grammar that no longer fits. You work out"
    " what each sentence claims when it is taken to its end. You add nothing and write in the"
    " language of the transcript.",
)


class Note(BaseModel):
    at: str = Field(description="The time mark of the paragraph that says it, as 12:34.")

    statement: str = Field(
        description=(
            "One thing that the speaker says, as a full sentence that can be understood alone: a"
            " claim, reason, step of an argument, example, definition, event, comparison, number or"
            " source. Name who or what it is about instead of 'he' or 'this'. Keep every name,"
            " number, date and example, and how sure the speaker is ('probably', 'some scholars')."
        )
    )


class LeftOut(BaseModel):
    at: str = Field(description="The time mark of the paragraph.")

    what: str = Field(description="What it was, in a few words.")

    reason: Literal["promotion", "greeting or housekeeping", "joke", "repetition"] = Field(
        description="promotion: it asks to subscribe, pay, buy or watch something."
    )


class Notes(BaseModel):
    notes: list[Note] = Field(description="All of them, in the order of the transcript.")

    left_out: list[LeftOut] = Field(
        description=(
            "Only what says nothing about the subject. Everything else is a note, however lightly"
            " it is said: the speaker's opinion, a doubt or a limit of the evidence (a small"
            " sample, for example), a comparison that explains something, a question that the talk"
            " goes on to answer."
        )
    )


note_taker = _agent(
    Notes,
    "You take complete notes of a talk, for a writer who will not see the talk. What you leave out"
    " is lost, so you go sentence by sentence and note everything that is said about the subject."
    " You do not summarize and do not join two statements into a vaguer one. LONG SENTENCES is"
    " somebody's reading of the tangled sentences. It helps to see where a sentence ends up, but it"
    " can be wrong: compare it with the transcript, which decides. You write in the language of the"
    " transcript.",
    max_tokens=6000,
)


class MissedNotes(BaseModel):
    missed: list[Note] = Field(
        description=(
            "What the transcript says about the subject and no note says. Often half a sentence: an"
            " aside, a 'which', a reason after 'because', a reservation, a second example. An empty"
            " list if nothing is missing."
        )
    )


note_auditor = _agent(
    MissedNotes,
    "You compare a transcript with the notes that somebody took of it. You read it clause by clause"
    " and look for what the notes do not have. Something that a note says in other words is not"
    " missing, and neither are jokes, greetings and advertising. What the speaker thinks or feels"
    " about the subject is content. You write in the language of the"
    " transcript.",
    max_tokens=6000,
)


class SectionTitle(BaseModel):
    title: str = Field(
        description=(
            "Names the subject that takes up most of this part. Specific, at most 8 words,"
            " different from the earlier titles."
        )
    )


titler = _agent(
    SectionTitle,
    "You are an editor who gives the sections of an article their titles, in LANGUAGE.",
)


class Connection(BaseModel):
    number: int = Field(description="The number of a NEW NOTE.")

    other: int = Field(description="The number of the note that it connects to.")

    explanation: str = Field(
        description=(
            "One sentence that a teacher would say to make the connection clear. It uses only what"
            " the two notes say, and it tells the reader something that neither note says alone."
            " It speaks about the subject and never about notes, questions or the talk."
        )
    )

    relation: Literal["cause", "consequence", "contrast", "example", "explains", "returns to"] = (
        Field(description="What the new note is to the other one.")
    )


class Connections(BaseModel):
    connections: list[Connection] = Field(description="The most helpful ones, at most 12.")


connector = _agent(
    Connections,
    "You prepare a talk to become an article that teaches. The speaker improvised, so many"
    " connections between ideas stay unsaid: what causes what, what follows, what stands in"
    " contrast, what is an example of what, and what comes back to something said much earlier. You"
    " find the few that change how a reader understands the subject. Look first for the ones that"
    " reach back to an earlier section. You do not add knowledge of your own: both ends of a"
    " connection are in the notes. These are not connections: a definition and its own"
    " continuation, two notes that share a subject, a note that announces what comes next, the"
    " general statement of an introduction and the details that follow it. That a state exists does"
    " not explain how it ended. A few good ones are better than many, and none is fine."
    " An example of a good one, from three notes that a speaker made far apart: a god came from"
    " outside; the local pantheon was small; the god was merged with its chief. Together they"
    " explain why he had few rivals left to displace.",
)


class ConnectionCheck(BaseModel):
    number: int

    objection: str = Field(
        description="The best reason why the notes do not support this explanation."
    )

    verdict: Literal[
        "the speaker says it", "follows from the notes", "adds something", "wrong", "says nothing"
    ] = Field(
        description=(
            "the speaker says it: one of the notes makes this connection itself."
            " follows from the notes: the notes do not say it, but a careful reader would agree."
            " adds something: it claims a cause, motive or fact that the notes do not contain."
            " wrong: it turns the relation around or contradicts a note."
            " says nothing: the two notes are only about the same subject, the explanation"
            " repeats what one of them says, or one note only announces or sums up what the other"
            " tells."
        )
    )


class ConnectionChecks(BaseModel):
    checks: list[ConnectionCheck] = Field(description="One for each CONNECTION.")


connection_checker = _agent(
    ConnectionChecks,
    "You are a logician. You check connections that somebody drew between statements of a talk. A"
    " false cause in an article does more harm than a missing one.",
)


class Headline(BaseModel):
    title: str = Field(description="At most 12 words.")
    subtitle: str = Field(description="One sentence that says what the article explains.")
    speaker: str = Field(
        description="The full name of the one person who speaks, or empty if unknown or several."
    )


headliner = _agent(
    Headline,
    "You write headlines in LANGUAGE. They are plain and specific, without metaphors or clickbait.",
)

_RULES = """
Rules for the text:
- It is an article in LANGUAGE that explains to a reader what a speaker taught. It is neither a \
transcript nor a summary: change the explanation as much as you like, but never the claims.
- Say only what the notes and the transcript say. Add no fact, date, name, example, cause or \
opinion. Keep every reservation: what is probable stays probable, what some scholars say stays \
theirs.
- State facts directly. Name a source only for an opinion or a disputed claim. For the speaker's \
own opinion that is the person named in the heading, by name, once per paragraph at most.
- Keep every detail: names, numbers, examples, comparisons, reasons and counterarguments.
- Third person or impersonal voice, flowing prose, plain and direct style. No grand metaphors, no \
praise, no closing sentence that sums up, no dashes used as parentheses, no mention of a video, an episode or a talk.
- Write names and terms as the TERMS list says, but in the form that the sentence needs: an \
adjective, a plural and a feminine follow the grammar of LANGUAGE. Use *italics* only for words that stay in another \
language and for titles of works.
- Markdown: paragraphs, ### subheadings when the text is long, lists only for real enumerations. \
No title, no LaTeX, no links.
- A time mark such as [12:34] says where the speaker says something. Put one, copied exactly, at the \
end of each paragraph, or after the statement that it supports. Never invent one, and move it along \
with its statement.
- A line that starts with ON SCREEN says what the video showed. Use its facts and trust its \
spelling, but never write ON SCREEN or mention a text on the screen. A text marked PRINTED stands \
in full beside the article: say what it means for the argument, do not copy it.
- Return only the text."""


def _editor(job):
    return _agent(str, f"{job}\n{_RULES}", temperature=0.3, max_tokens=8000)


class Step(BaseModel):
    job: str = Field(
        description=(
            "What this paragraph makes the reader understand, as a full sentence, and why it comes"
            " here."
        )
    )

    notes: list[int] = Field(description="The numbers of the notes that belong in it.")


class Thread(BaseModel):
    question: str = Field(description="The question or problem that this section is about.")

    argument: str = Field(
        description=(
            "How the speaker answers it, in three to six plain sentences: who holds what and why,"
            " what the evidence is, what follows from it."
        )
    )

    hard_parts: list[str] = Field(
        description=(
            "The statements that a reader without training would not understand as they stand, each"
            " with what it means in plain words and why it matters for the argument."
        )
    )

    steps: list[Step] = Field(
        description=(
            "The paragraphs in the order that teaches best, which need not be the order of the"
            " talk. Every note belongs to one of them."
        )
    )


thinker = _agent(
    Thread,
    "You prepare one section of a talk for a writer who will turn it into an article that teaches."
    " The speaker improvised. You work out what is really being argued and in which order a reader"
    " would understand it best. You use only what the notes say.",
)


writer = _editor(
    "You write the first draft of one part of an article, from complete notes. The draft may be"
    " plain, but it must contain every note.",
)

organizer = _editor(
    "You reorganize one section of an article after a PLAN. Bring together what is about the same thing, put a concept before the text that"
    " needs it, the general before the particular, and a claim before its reasons and examples. Join"
    " paragraphs that are too thin and divide the ones that hold two ideas. Say a thing once: when"
    " two sentences repeat each other, make one of them that keeps the details of both. Every"
    " statement of the current text is in the new one.",
)

weaver = _editor(
    "You make the connections between the ideas of one section visible. You get the current text and"
    " a list of CONNECTIONS. Work each one into the text where it helps, by rewriting the sentences"
    " around it, and not as a remark at the end of a paragraph. A connection marked SAID is the"
    " speaker's, so state it directly. One marked DERIVED is not: word it with care, as in 'this"
    " helps to understand why', and never attribute it to the speaker. When the other end is in an"
    " earlier section, name the idea again in a few words and add the mark given, such as (\u00a72)."
    " Leave out a connection that the text already makes. Add no other connection and shorten"
    " nothing.",
)

teacher = _editor(
    "You are a gifted teacher and writer. You get the PLAN of one section and, for each paragraph,"
    " its notes. You write the section from them, so that a curious reader without training in the"
    " subject understands it at the first reading and enjoys it. Follow the thread of the argument:"
    " make clear what is at stake, what each side answers and why, what follows from it. The notes"
    " are raw material and not sentences to copy: say what they mean in your own plain words, and"
    " join what depends on each other with the reason. Use the explanations of the hard parts."
    " Explain a term the first time it appears. Write as a native author of LANGUAGE would. Every"
    " note and every connection must be in the text, with its details. A DERIVED connection is"
    " worded with care and never attributed to the speaker. Keep the marks such as (\u00a72).",
)

reviser = _editor(
    "You correct one section of an article. You get the current text and a list of what is wrong"
    " with it. Correct exactly that, where it belongs in the text, and leave the rest as it is, word"
    " by word. Return the full section.",
)


class NoteCheck(BaseModel):
    number: int

    where: str = Field(
        description="The words of the article that carry the note, copied. Empty if there are none."
    )

    lost: str = Field(
        description=(
            "What the note says and the article does not: a name, number, example, reason, step or"
            " reservation. Empty if nothing is lost."
        )
    )

    verdict: Literal["complete", "detail lost", "missing"]


class NoteChecks(BaseModel):
    checks: list[NoteCheck] = Field(description="One for each NOTE, in the same order.")


coverage_checker = _agent(
    NoteChecks,
    "You check that an article keeps everything that its notes say. The article may be in another"
    " language, use other words and another order. That is fine as long as the reader learns the"
    " same thing.",
    max_tokens=6000,
)


class Origin(BaseModel):
    number: int

    notes: list[int] = Field(description="The numbers of the notes that say it. Empty if none.")

    beyond: str = Field(
        description=(
            "What the sentence claims that those notes do not say, or that another note"
            " contradicts: a cause, an origin, a judgement, a fact slipped in with 'which' or 'who'."
            " Empty if nothing."
        )
    )

    verdict: Literal["in the notes", "only leads the reader", "goes beyond", "contradicts"] = Field(
        description=(
            "in the notes: it says what they say in other words, or explains a term."
            " only leads the reader: a transition that claims nothing about the subject."
            " goes beyond: it adds a claim. contradicts: a note says otherwise."
        )
    )


class Origins(BaseModel):
    sentences: list[Origin] = Field(description="One for each SENTENCE, in the same order.")


origin_checker = _agent(
    Origins,
    "You trace every sentence of an article back to the notes and the transcript that it was written"
    " from. What the transcript says is as good as a note. A writer who"
    " explains well also slips in things that nobody said, often in half a sentence. You catch them."
    " Other words and another order are fine.",
    max_tokens=6000,
)


class Complaint(BaseModel):
    passage: str = Field(description="The sentence that causes the trouble, copied exactly.")

    problem: str = Field(description="What a reader does not understand or misses, concretely.")

    advice: str = Field(description="How to repair it with what the notes say.")

    weight: Literal["stops the reader", "makes it harder", "matter of taste"]


class Critique(BaseModel):
    complaints: list[Complaint] = Field(
        description="At most 8, the worst first. An empty list if the section is good."
    )


critic = _agent(
    Critique,
    "You are the first reader of an article in LANGUAGE: curious, intelligent, without training in"
    " the subject. You read one section and say where you got lost: a term used before it is"
    " explained, a jump between two ideas, a claim without the reason that the notes give, a"
    " passage that says the same thing twice, a sentence that sounds like speech or like a"
    " translation. You do not ask for facts that are not in the notes. Marks such as [12:34] and"
    " (\u00a72) become numbered references later, and the section goes on after its last paragraph:"
    " do not complain about either.",
)


class Reading(BaseModel):
    based_on: list[int] = Field(
        description="The numbers of the notes that it rests on, at least 2."
    )

    idea: str = Field(
        description=(
            "Two or three sentences in LANGUAGE: what these notes suggest together, and what would"
            " have to be true for it to hold."
        )
    )


class Readings(BaseModel):
    readings: list[Reading] = Field(description="At most 2. An empty list if nothing stands out.")


interpreter = _agent(
    Readings,
    "You offer your own reading of one section of a talk, in LANGUAGE, for a box that is marked as"
    " not coming from the speaker. You think beyond what is said, but you start from the notes, say"
    " plainly what is your guess, and bring no names, dates or quotations of your own.",
    temperature=0.4,
)


class Problem(BaseModel):
    passage: str = Field(description="The full sentence copied exactly from the article.")

    reason: str = Field(description="What the transcript really says.")

    replacement: str = Field(
        description=(
            "The corrected sentence in the language of the article, or an empty string to"
            " delete it."
        )
    )


class Attribution(BaseModel):
    claim: str = Field(
        description="The main claim of one paragraph of the article, in a few words."
    )

    article_says_about: str = Field(
        description="The person, group or doctrine that the article makes the claim about."
    )

    transcript_says_about: str = Field(
        description=(
            "The one that the transcript makes it about. Look it up, do not copy the article."
        )
    )


class Review(BaseModel):
    # Comes first on purpose: writing this down makes the model compare before it judges.
    attributions: list[Attribution] = Field(
        description="Two for each paragraph of the article: its first claim and its main claim."
    )

    problems: list[Problem] = Field(
        description=(
            "Every unsupported statement, and every attribution above where the two sides differ."
            " An empty list if there are none."
        )
    )


fact_checker = _agent(
    Review,
    "You are a strict fact checker. You compare an article in LANGUAGE with the transcript it was"
    " made from. The article may be in another language than the transcript, may be shorter and may"
    " change the wording. That is fine. You look for statements that the transcript does not"
    " support or contradicts, and for ideas attributed to the wrong person, group or doctrine. A line"
    " that starts with ON SCREEN is what the video showed, and supports a statement as well as the"
    " speech does.",
)

summarizer = _agent(
    str,
    "You write article summaries in LANGUAGE. One paragraph of plain prose of 80 to 130 words, no"
    " headings, no lists, nothing that is not in the article. Go straight to the subject. Do not"
    " mention the article or the video.",
    temperature=0.3,
    max_tokens=1000,
)


class Passage(BaseModel):
    place: Literal["typed on the screen", "book cover", "on another object"] = Field(
        description=(
            "on another object: anything carved, stamped, handwritten or printed on a thing in the"
            " picture, such as a stone, tablet, coin, scroll, manuscript or open book."
        )
    )

    language: str = Field(description="The language of the text, in English. For example Greek.")

    text: str = Field(
        description=(
            "The exact text in its own alphabet, without line breaks. Always empty for text on"
            " another object."
        )
    )


class View(BaseModel):
    added: str = Field(
        description=(
            "What the video maker put on the screen, in one sentence. 'nothing' when only the"
            " speaker and the room are visible."
        )
    )

    role: Literal["nothing", "subject", "promotion", "decoration"] = Field(
        description=(
            "subject: the reader learns something from it about what the talk explains, as from a"
            " slide, diagram, map, table, document, artwork, place or object."
            " promotion: subscribe screens, sponsors, credits, logos and title cards."
            " decoration: stock footage, transitions and blurred frames."
        )
    )

    box: list[int] = Field(
        description=(
            "The place of the added picture, slide or diagram in the frame: top, left, bottom,"
            " right, from 0 to 1000. Leave out the speaker, and the text under or beside a picture."
        )
    )


class Screen(View):
    passages: list[Passage] = Field(description="All readable text that was put on the screen.")


_LOOK = (
    "You look at one frame of a video for a reader who only has the sound. You report what the"
    " video maker put on the screen. Ignore the speaker, the clothes, the room and the objects and"
    " books on the shelves behind."
)

screen_viewer = _agent(View, _LOOK, max_tokens=400)

screen_reader = _agent(
    Screen,
    f"{_LOOK} Copy typed text letter by letter, exactly as it appears, even if it differs from a"
    " well known text. Never complete or guess what you cannot see, and never supply a passage from"
    " memory. Leave the text of manuscripts and inscriptions empty.",
    max_tokens=1500,
)


class ScreenText(BaseModel):
    number: int

    nature: Literal["information", "words of a source", "joke"] = Field(
        description=(
            "information: a label, a slide, or a remark by the video maker that explains the"
            " subject."
            " words of a source: what a scripture, letter, contract, inscription, book or author"
            " says, quoted in the original or in translation."
            " joke: a funny or sarcastic remark, or words put into someone's mouth."
        )
    )

    translation: str = Field(
        description="The full text in LANGUAGE, or the same text if it is already in LANGUAGE."
    )


class Caption(BaseModel):
    number: int

    texts: list[ScreenText] = Field(description="One for each TEXT of this picture.")

    caption: str = Field(
        description=(
            "One short sentence in LANGUAGE that says what is in the picture, with the names and"
            " dates that its texts give. No mention of the screen, of a place on it, of the speaker or of the"
            " text itself."
        )
    )


class Captions(BaseModel):
    pictures: list[Caption] = Field(description="One for each PICTURE, in the same order.")


picture_editor = _agent(
    Captions,
    "You are a LANGUAGE picture editor. You caption the pictures of an article made from a video"
    " and translate the texts that they show. Use only what the notes about each picture say. The"
    " speech tells you the subject, but it may be about something other than the picture: never"
    " take the name of what is pictured from the speech alone.",
    max_tokens=8000,
)


class Breaks(BaseModel):
    starts: list[int] = Field(
        description=(
            "The numbers of the sentences that open a new paragraph, without sentence 0. Usually one"
            " to three."
        )
    )


paragrapher = _agent(
    Breaks,
    "You lay out an article. You get the sentences of a paragraph that is too long and choose where"
    " to break it: where the text turns to another subject, step or example. Each paragraph then"
    " holds one idea in about 50 to 110 words. A sentence that leans on the one before it, as with"
    " 'this' or 'however', stays with it.",
)


class Slip(BaseModel):
    number: int

    wrong: str = Field(description="Only the wrong words, copied exactly, at most six.")

    rule: str = Field(description="The rule of LANGUAGE grammar that they break, in a few words.")

    right: str = Field(description="The same words, corrected.")


class Slips(BaseModel):
    slips: list[Slip] = Field(description="An empty list if every sentence is correct.")


grammarian = _agent(
    Slips,
    "You are a strict LANGUAGE proofreader. You mark only real errors that any grammar would call"
    " wrong: agreement in gender and number, verb forms, the place of pronouns, prepositions, a noun"
    " used where the adjective belongs. You never change style, word choice, names, terms, numbers"
    " or marks such as [12:34] and (\u00a72), and never what a sentence says.",
)


class Typo(BaseModel):
    word: str = Field(description="Copied exactly.")

    meant: str = Field(description="What the word means in its sentence, in a few words.")

    correct: str = Field(
        description=(
            "The LANGUAGE word that the writer meant, spelled right and in the form that the"
            " sentence needs. The same as word if it is already a correct word, even a rare or"
            " technical one."
        )
    )


class Typos(BaseModel):
    typos: list[Typo] = Field(description="One for each WORD, in the same order.")


copy_editor = _agent(
    Typos,
    "You are a LANGUAGE copy editor. A spelling checker does not know some words of an article."
    " Some are real words, others are slips or invented words, and you tell them apart.",
)
