import pytest

from yt_to_article import agents, passes
from yt_to_article.llm import NoUsableReply
from yt_to_article.transcript import Block

BLOCKS = [Block(10, "One is said."), Block(20, "Two is said."), Block(30, "Buy a shirt.")]


class FakeLLM:
    """Answers each agent from its own queue. The last answer repeats."""

    def __init__(self, **replies):
        replies.setdefault("note_auditor", [agents.MissedNotes(missed=[])])
        replies.setdefault("origin_checker", [agents.Origins(sentences=[])])
        self.replies = {id(getattr(agents, name)): list(r) for name, r in replies.items()}
        self.prompts = []

    def ask(self, agent, prompt, *args, **kwargs):
        self.prompts.append(prompt)
        queue = self.replies[id(agent)]
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(reply, Exception):
            raise reply

        return reply


def noted(*notes, left_out=()):
    return agents.Notes(
        notes=[agents.Note(at=at, statement=text) for at, text in notes],
        left_out=[agents.LeftOut(at=at, what="x", reason="promotion") for at in left_out],
    )


def lost(*numbers):
    return agents.NoteChecks(
        checks=[
            agents.NoteCheck(number=n, where="", lost="the reason", verdict="missing")
            for n in numbers
        ]
    )


def section(llm, index=0):
    notes = [{"at": 10, "text": "One is said."}, {"at": 20, "text": "Two is said."}]
    sections = [{"title": "Title", "notes": notes, "first": 0, "end": 3} for _ in range(index + 1)]
    return passes.Section(
        llm, {"title": "A", "speaker": ""}, sections, index, BLOCKS, [], "English", "en"
    )


NO_PROBLEMS = agents.Review(attributions=[], problems=[])
DONE = {"text": "Before [00:10].", "lost": [], "connections": [], "done": False, "unfixed": []}


def test_every_paragraph_is_noted_or_left_out():
    llm = FakeLLM(note_taker=[noted(("00:10", "One."), left_out=["00:30"]), noted()])
    taken = passes.take_notes(llm, BLOCKS, [])
    assert taken["notes"] == [{"at": 10, "text": "One."}, {"at": 20, "text": "Two is said."}]
    assert [c["at"] for c in taken["left_out"]] == [30]
    assert "One is said." not in llm.prompts[-1]


def test_what_the_notes_missed_is_added():
    aside = agents.Note(at="00:20", statement="An aside.")
    llm = FakeLLM(
        note_taker=[noted(("00:10", "One."), ("00:20", "Two."), ("00:30", "Three."))],
        note_auditor=[agents.MissedNotes(missed=[aside])],
    )
    texts = [n["text"] for n in passes.take_notes(llm, BLOCKS, [])["notes"]]
    assert texts == ["One.", "Two.", "An aside.", "Three."]


def test_a_draft_gets_its_lost_points_back():
    llm = FakeLLM(
        writer=["### Title\n\nOne [00:10]. Invented [00:17]."],
        fact_checker=[NO_PROBLEMS],
        coverage_checker=[lost(1), lost()],
        reviser=["One [00:10]. Two [00:20]."],
    )
    state = section(llm).advance(1, None)
    assert state["text"] == "One [00:10]. Two [00:20]." and state["lost"] == []


def test_a_version_that_loses_points_is_thrown_away():
    llm = FakeLLM(
        thinker=[agents.Thread(question="q", argument="a", hard_parts=[], steps=[])],
        organizer=["Shorter."],
        fact_checker=[NO_PROBLEMS],
        coverage_checker=[lost(0, 1)],
        reviser=["Still short."],
    )
    assert section(llm).advance(2, DONE)["text"] == DONE["text"]


def test_a_pass_without_a_usable_answer_keeps_the_text():
    llm = FakeLLM(teacher=[NoUsableReply("cut")], writer=[NoUsableReply("cut")])
    assert section(llm).advance(4, DONE)["text"] == DONE["text"]
    with pytest.raises(NoUsableReply):
        section(llm).advance(1, None)


def test_the_critic_ends_the_work_when_only_taste_is_left():
    def complaint(weight):
        return agents.Complaint(passage="Before", problem="p", advice="a", weight=weight)

    llm = FakeLLM(
        critic=[
            agents.Critique(complaints=[complaint("stops the reader")]),
            agents.Critique(complaints=[complaint("matter of taste")]),
        ],
        reviser=["After [00:10]."],
        fact_checker=[NO_PROBLEMS],
        coverage_checker=[lost()],
    )
    state = section(llm).advance(5, DONE)
    assert state["text"] == "After [00:10]." and not state["done"]
    assert section(llm).advance(6, state)["done"]


def test_only_connections_that_a_second_agent_accepts():
    def connection(number, other):
        return agents.Connection(number=number, other=other, relation="cause", explanation="e")

    llm = FakeLLM(
        # Notes 0 and 1 are of section 1, notes 2 and 3 of section 2. 9 does not exist.
        connector=[
            agents.Connections(
                connections=[connection(2, 0), connection(3, 2), connection(3, 1), connection(2, 9)]
            )
        ],
        connection_checker=[
            agents.ConnectionChecks(
                checks=[
                    agents.ConnectionCheck(number=i, objection="", verdict=verdict)
                    for i, verdict in enumerate(
                        ["follows from the notes", "the speaker says it", "adds something"]
                    )
                ]
            )
        ],
    )
    accepted, proposed = passes.connect(llm, section(llm, 1).sections, 1)
    assert proposed == 3
    assert [(c["said"], c["section"]) for c in accepted] == [(False, 1), (True, 0)]


def test_section_marks_must_lead_to_an_earlier_section():
    clean = section(FakeLLM(), 1)._clean
    assert clean("As seen (\u00a71). Not (\u00a72) or \u00a77.") == "As seen (\u00a71). Not or."


def test_a_reading_rests_on_two_notes():
    readings = [
        agents.Reading(based_on=[0, 1], idea="Both."),
        agents.Reading(based_on=[0, 8], idea="One."),
    ]
    llm = FakeLLM(interpreter=[agents.Readings(readings=readings)])
    assert section(llm).interpret() == [{"text": "Both.", "at": [10, 20]}]


def test_a_sentence_that_nobody_said_is_taken_out():
    origin = agents.Origin(number=1, notes=[], beyond="a home", verdict="contradicts")
    llm = FakeLLM(origin_checker=[agents.Origins(sentences=[origin])])
    text = "He came from outside, they say [00:10]. He was at home in that place (\u00a71)."
    assert passes.added_claims(llm, text, ["He came from outside."], []) == [
        ("He was at home in that place.", "a home")
    ]


def test_long_paragraphs_break_without_changing_a_word():
    sentence = "This was in the sixth century a.C. Then " + "word " * 25 + "ended [00:10]."
    text = "Short one.\n\n" + " ".join([sentence] * 6)
    llm = FakeLLM(paragrapher=[agents.Breaks(starts=[1, 3, 5, 99])])
    result = passes.split_paragraphs(llm, text)
    assert result.split() == text.split()
    assert [len(p.split()) > 40 for p in result.split("\n\n")] == [False, True, True]
