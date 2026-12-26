import pytest

from yt_to_article import agents, article
from yt_to_article.transcript import Block

META = {"title": "Talk", "channel": "", "description": "", "chapters": []}
LOGOS = "\u03bb\u03cc\u03b3\u03bf\u03c2"


class FakeLLM:
    def __init__(self, *replies):
        self.replies = list(replies)

    def ask(self, agent, *args, **kwargs):
        given = self.replies and isinstance(self.replies[0], agents.Identities)
        if agent is agents.identifier and not given:
            return agents.Identities(identities=[])

        return self.replies.pop(0)


def talk(count, words=60):
    return [Block(i * 25, " ".join(["word"] * words)) for i in range(count)]


def problem(passage, replacement):
    return agents.Problem(passage=passage, reason="", replacement=replacement)


def entry(term, definition="A definition."):
    return agents.Definition(term=term, translated=term, definition=definition, from_talk=True)


def checks(*accepted):
    return agents.FixChecks(
        checks=[
            agents.FixCheck(number=i, reason="", verdict="misspelled" if a else "different")
            for i, a in enumerate(accepted)
        ]
    )


def spelled(heard, correct, original="", person=False, explain=True):
    return agents.Spelling(
        heard=heard,
        identity="",
        correct=correct,
        original_script=original,
        person=person,
        explain=explain,
    )


def person(heard, correct, **kwargs):
    return spelled(heard, correct, person=True, **kwargs)


@pytest.mark.parametrize(
    "starts", [[], [3, 7], [70, 0, 70], [-2, 999], [1, 2, 3], [99], list(range(100))]
)
def test_sections_cover_the_talk_and_stay_within_the_limits(starts):
    blocks = talk(100)
    ranges = article.even_out(starts, blocks)
    assert [i for first, end in ranges for i in range(first, end)] == list(range(100))
    sizes = [sum(b.words for b in blocks[first:end]) for first, end in ranges]
    assert min(sizes) >= article.MIN_SECTION
    assert max(sizes) <= article.MAX_SECTION + 60


def test_a_very_short_talk_is_one_section():
    assert article.even_out([1], talk(3)) == [[0, 3]]


def test_chapters_decide_the_sections():
    chapters = [{"start": at, "title": ""} for at in (0, 260, 505)]
    assert article.cut(FakeLLM(), META | {"chapters": chapters}, talk(30)) == [
        [0, 10],
        [10, 20],
        [20, 30],
    ]


def test_planning_prompt_does_not_grow_with_the_talk():
    class Recorder:
        def ask(self, agent, prompt):
            self.size = len(prompt)
            return agents.Cuts(starts=[])

    llm = Recorder()
    article.cut(llm, META, [Block(i * 25, "international " * 60) for i in range(1500)])
    assert llm.size < 60_000


def study(blocks, spellings, *replies):
    heard = [s.heard for s in spellings]
    llm = FakeLLM(agents.Terms(terms=heard), agents.Spellings(spellings=spellings), *replies)
    return article.study(llm, META, blocks, lambda _: None)


def test_study_applies_only_confirmed_corrections():
    blocks = [Block(10, "He spoke of manolatry and exodus."), Block(50, "Nothing else.")]
    result = study(
        blocks,
        [
            spelled("manolatry", "monolatry"),
            spelled("exodus", "exodos"),
            spelled("invented", "invented"),
        ],
        checks(False, True),
    )
    assert blocks[0].text == "He spoke of monolatry and exodus."
    assert [(t["term"], t["at"]) for t in result["terms"]] == [("exodus", 10), ("monolatry", 10)]
    assert [f["heard"] for f in result["fixes"]] == ["manolatry"]


def identified(heard, correct):
    return agents.Identities(
        identities=[agents.Identity(heard=heard, described="", candidates=[], correct=correct)]
    )


def test_a_misheard_name_that_looks_real_is_found_by_its_meaning():
    blocks = [Block(0, "El Yom was the highest god.")]
    result = study(
        blocks, [spelled("El Yom", "El Yom")], identified("El Yom", "El Elyon"), checks(True)
    )
    assert blocks[0].text == "Elyon was the highest god."
    assert [t["term"] for t in result["terms"]] == ["Elyon"]


def test_a_name_that_the_talk_also_uses_is_somebody_else():
    blocks = [Block(0, "Elijah came before Elisha.")]
    study(
        blocks,
        [person("Elijah", "Elijah"), person("Elisha", "Elisha")],
        identified("Elisha", "Elijah"),
    )
    assert blocks[0].text == "Elijah came before Elisha."


def test_grammar_corrections_stay_small():
    text = "Ele tornaria-se o deus supremo [00:10]. Os textos dizem outra coisa aqui."

    def slip(number, wrong, right):
        return agents.Slip(number=number, wrong=wrong, rule="", right=right)

    slips = [
        slip(0, "tornaria-se", "se tornaria"),
        slip(0, "[00:10]", "[00:20]"),
        slip(
            1, "Os textos dizem outra coisa aqui.", "Os textos negam isso de forma clara e total."
        ),
        slip(1, "ausente", "presente"),
        slip(7, "Os", "As"),
    ]
    fixed, changes = article.fix_grammar(FakeLLM(agents.Slips(slips=slips)), text, "Portuguese")
    assert fixed == text.replace("tornaria-se", "se tornaria")
    assert changes == [("tornaria-se", "se tornaria")]


def test_two_spellings_of_a_person_become_one_everywhere():
    blocks = [
        Block(0, "He wrote to William Hewell."),
        Block(90, "William Huell agreed. Huell's idea won."),
    ]
    result = study(
        blocks,
        [person("William Hewell", "William Whewell"), person("William Huell", "William Whewell")],
        checks(True, True),
        checks(True, True),
    )
    assert [b.text for b in blocks] == [
        "He wrote to William Whewell.",
        "William Whewell agreed. Whewell's idea won.",
    ]
    assert [(t["term"], t["uses"]) for t in result["terms"]] == [("William Whewell", 2)]


def test_a_spelling_nobody_listed_is_checked_too():
    blocks = [
        Block(0, "William Huell agreed."),
        Block(90, "Huel further suggested it. Hull is a town."),
    ]
    result = study(
        blocks,
        [person("William Huell", "William Whewell")],
        checks(True),
        checks(True, True, False),
    )
    assert blocks[1].text == "Whewell further suggested it. Hull is a town."
    assert len(result["terms"]) == 1


def test_terms_not_worth_an_entry_are_corrected_but_left_out():
    blocks = [Block(0, "I am Jonh Smyth and this is the ousia.")]
    result = study(
        blocks,
        [person("Jonh Smyth", "John Smyth", explain=False), spelled("ousia", "ousia")],
        checks(True),
    )
    assert "John Smyth" in blocks[0].text
    assert [t["term"] for t in result["terms"]] == ["ousia"]


def test_excerpts_are_found_in_text_without_spaces():
    text = "\u4ed6\u8ba8\u8bba\u4e86\u8003\u7a0b\u5e8f\u7684\u95ee\u9898"
    assert article._contexts([Block(0, text)], text[4:7])


def test_a_surname_is_not_corrected_to_the_full_name():
    spellings = [spelled("Kaufman", "Walter Kaufmann")]
    assert article.confirm_fixes(FakeLLM(checks(True)), META, talk(1), spellings) == [
        ("Kaufman", "Kaufmann")
    ]
    assert article._same_length("homo usios", "homoousios") == "homoousios"
    assert article._same_length("El Yom", "El Elyon") == "Elyon"
    assert article._same_length("Sanagustin", "San Agustin") == "San Agustin"
    assert article._same_length("George Stoney", "George Johnstone Stoney") == "George Stoney"
    assert article._same_length("Max Plank", "Max Karl Ernst Ludwig Planck") == "Max Planck"


def test_a_corrected_surname_leaves_other_words_and_people_alone():
    blocks = [Block(0, "Karl Marks wrote it. This marks a turn.")]
    study(blocks, [person("Karl Marks", "Karl Marx")], checks(True), checks(True))
    assert blocks[0].text == "Karl Marx wrote it. This marks a turn."

    blocks = [Block(0, "Adam Smyth wrote. Ethel Smyth composed.")]
    result = study(
        blocks,
        [person("Adam Smyth", "Adam Smith"), person("Ethel Smyth", "Ethel Smyth")],
        checks(True),
        checks(False),
    )
    assert blocks[0].text == "Adam Smith wrote. Ethel Smyth composed."
    assert [t["term"] for t in result["terms"]] == ["Adam Smith", "Ethel Smyth"]


def test_inflected_names_are_not_proposed():
    blocks = [Block(0, "Lutter schrieb. Lutters Thesen, Luthers Bibel, Lutheraner.")]
    assert list(article._other_forms(blocks, [("Lutter", "Luther")])) == [("Lutter", "Luther")]


def test_a_term_is_found_after_the_fix_of_another_changed_it():
    blocks = [Block(0, "Huell met William Huell. The Huell hypothesis.")]
    result = study(
        blocks,
        [
            person("Huell", "Whewell", explain=False),
            person("William Huell", "William Whewell"),
            spelled("Huell hypothesis", "Huell hypothesis"),
        ],
        checks(True, True),
    )
    assert [t["term"] for t in result["terms"]] == ["William Whewell", "Whewell hypothesis"]


def test_the_speller_is_asked_again_for_what_it_left_out():
    blocks = [Block(0, "The ousia, the logos and the hypostasis.")]
    llm = FakeLLM(
        agents.Terms(terms=["", "ousia", "logos", "hypostasis"]),
        agents.Spellings(spellings=[spelled("Ousia", "ousia")]),
        agents.Spellings(spellings=[spelled("logos", "logos")]),
    )
    result = article.study(llm, META, blocks, lambda _: None)
    assert {t["term"] for t in result["terms"]} == {"ousia", "logos", "hypostasis"}


def test_talks_without_spaces_between_words():
    vitamin = "\u7ef4\u751f\u7d20"
    blocks = [Block(0, f"{vitamin}\u897f\u5f88\u91cd\u8981\u3002Hegal\u8bf4\u3002")]
    result = study(
        blocks,
        [spelled(f"{vitamin}\u897f", f"{vitamin}C"), person("Hegal", "Hegel")],
        checks(True, True),
        checks(),
    )
    assert blocks[0].text.startswith(f"{vitamin}C") and "Hegel" in blocks[0].text
    assert {t["term"] for t in result["terms"]} == {f"{vitamin}C", "Hegel"}


def test_original_script_must_not_be_latin():
    result = study(
        [Block(0, "The logos and the ousia.")],
        [spelled("logos", "logos", LOGOS), spelled("ousia", "ousia", "ousia")],
    )
    assert {t["term"]: t["original"] for t in result["terms"]} == {"logos": LOGOS, "ousia": ""}


def test_glossary_shows_an_original_spelling_only_when_two_answers_agree():
    anodos = "\u1f04\u03bd\u03bf\u03b4\u03bf\u03c2"
    terms = [
        {"term": "anodos", "original": "\u1f04\u03bd\u03c9\u03b4\u03bf\u03c2", "at": 0},
        {"term": "ion", "original": "", "at": 0},
        {"term": "ousia", "original": "\u03bf\u1f55\u03c3\u03b9\u03b1", "at": 0},
    ]

    def reply(*words):
        return agents.Originals(
            words=[agents.Original(term=t, roots="", dictionary_form=w) for t, w in words]
        )

    ousia = "\u03bf\u1f50\u03c3\u03af\u03b1"
    llm = FakeLLM(
        agents.Definitions(entries=[entry("anodos"), entry("ion"), entry("ousia")]),
        reply(("Anodos", anodos), ("ousia", ousia)),
        reply(("ousia", "\u03bf\u1f54\u03c3\u03b9\u03b1"), ("anodos", anodos)),
    )
    result = article.define(
        llm, META, [Block(0, "anodos ion ousia")], terms, "English", lambda _: None
    )
    assert [g["original"] for g in result["entries"]] == [anodos, "", ""]


def test_glossary_asks_again_for_missing_and_cut_definitions_and_reports_the_rest():
    terms = [{"term": t, "original": "", "at": 0} for t in ("one", "two", "three")]
    llm = FakeLLM(
        agents.Definitions(entries=[entry("one"), entry("two", definition="Cut in the")]),
        agents.Definitions(entries=[entry("two")]),
    )
    result = article.define(
        llm, META, [Block(0, "one two three")], terms, "English", lambda _: None
    )
    assert [g["term"] for g in result["entries"]] == ["one", "two"]
    assert result["undefined"] == ["three"]


def test_localize():
    glossary = [
        {"term": "Danube", "translated": "Dan\u00fabio", "original": ""},
        {"term": "Arianism", "translated": "Arianismo", "original": ""},
        {"term": "Logos", "translated": "Verbo", "original": LOGOS},
        {"term": "traditor", "translated": "traditor", "original": ""},
    ]
    text = "O *Danube* e o *Arianismo*, o *Logos*, o *traditor*."
    assert (
        article.localize(text, glossary) == "O Dan\u00fabio e o Arianismo, o *Logos*, o *traditor*."
    )


def test_review_finds_a_passage_quoted_without_its_markup():
    text = "First is fine. The *logos* is a \u201cperson\u201d here [00:10]. Last."
    llm = FakeLLM(
        agents.Review(
            attributions=[],
            problems=[
                problem('The logos is a "person" here.', "The logos is a word."),
                problem("This is nowhere at all.", "x"),
            ],
        )
    )
    fixed, reasons, unfixed = article.check_facts(
        llm, text, [Block(10, "Text.")], [], [], "English"
    )
    assert fixed.startswith("First is fine. The logos is a word.") and fixed.endswith("Last.")
    assert len(reasons) == 1 and unfixed == ["This is nowhere at all."]


def test_summary_sees_the_end_of_every_section():
    class Recorder:
        def ask(self, agent, prompt, language):
            self.user = prompt
            return "Summary."

    llm = Recorder()
    article.summarize(
        llm,
        "A",
        [{"title": str(i), "markdown": "x" * 5000 + f"END{i}"} for i in range(14)],
        "English",
    )
    assert all(f"END{i}" in llm.user for i in range(14)) and len(llm.user) < 40_000


def test_typos_are_fixed_only_with_a_real_and_similar_word():
    typos = agents.Typos(
        typos=[
            agents.Typo(word=w, meant="", correct=c)
            for w, c in (("confloito", "conflito"), ("cercaas", "xyzw"), ("coeternas", "coeternas"))
        ]
    )
    text = "Um confloito de cercaas pessoas coeternas."
    found = article.find_typos(FakeLLM(typos), text, "", "Brazilian Portuguese", "pt-BR")
    assert article.fix_typos(text, found) == "Um conflito de cercaas pessoas coeternas."


def test_a_definition_may_end_in_a_quotation():
    llm = FakeLLM(
        agents.Definitions(entries=[entry("Dasein", definition='A word that means "being there."')])
    )
    terms = [{"term": "Dasein", "original": "", "at": 0}]
    assert (
        article.define(llm, META, [Block(0, "Dasein")], terms, "English", lambda _: None)[
            "undefined"
        ]
        == []
    )


def seen(*texts, role="subject"):
    passages = [
        agents.Passage(place=place, language=language, text=text) for text, language, place in texts
    ]
    return agents.Screen(added="A slide", role=role, passages=passages, box=[0, 0, 1000, 1000])


def read(*replies, ocr=()):
    return article.read_screen(FakeLLM(*replies), lambda side: b"", list(ocr))


TYPED = "typed on the screen"


def test_a_latin_text_has_to_be_seen_by_the_system_too():
    true, invented = "Great Isaiah Scroll", "Remember the sabbath day"
    screen = seen((true, "English", TYPED), (invented, "English", TYPED))
    found = read(screen, ocr=["reat", "saiah Scroll"])
    assert [t["text"] for t in found["texts"]] == [true]


def test_a_name_that_the_system_did_not_see_needs_a_second_reading():
    first, second = (seen((f"{n} the homeland", "English", TYPED)) for n in ("Mizraim", "Midian"))
    ocr = ["1l.- the homeland"]
    assert read(first, second, ocr=ocr)["texts"] == []
    assert len(read(first, first, ocr=ocr)["texts"]) == 1


def test_other_alphabets_need_two_equal_readings():
    greek, other = (LOGOS, "Greek", TYPED), (LOGOS[:-1], "Greek", TYPED)
    assert [t["text"] for t in read(seen(greek), seen(greek))["texts"]] == [LOGOS]
    assert read(seen(greek), seen(other))["texts"] == []


def test_ancient_scripts_and_manuscripts_are_never_copied():
    paleo = ("\U00010909\U00010907\U00010905\U00010904", "Hebrew", TYPED)
    assert read(seen(paleo), seen(paleo))["texts"] == []
    assert read(seen((LOGOS, "Greek", "on another object")))["texts"] == []


def test_a_frame_without_content_is_skipped():
    assert read(seen(role="promotion")) is None


def captioned(texts, *natures):
    scene = {"at": 0, "shows": "", "texts": [{"text": t, "language": ""} for t in texts]}
    notes = [
        agents.ScreenText(number=i, nature=n, translation=f"T{i}") for i, n in enumerate(natures, 1)
    ]
    reply = agents.Captions(pictures=[agents.Caption(number=0, texts=notes, caption="C")])
    # The first answer lacks the texts, so the picture is asked for again.
    cut = agents.Captions(pictures=[agents.Caption(number=0, texts=[], caption="")])
    replies = [cut, reply] if texts else [reply]
    return article.caption(FakeLLM(*replies), [scene], talk(1), "Portuguese", lambda done: None)


def test_only_full_quotations_are_printed():
    long = "In the beginning was the Word and the Word was with God"
    texts = [long, "Mesha Stele", LOGOS + " " + LOGOS, long]
    source = "words of a source"
    (scene,) = captioned(texts, source, source, source, "information")
    assert [t["printed"] for t in scene["texts"]] == [True, False, True, False]
    assert scene["texts"][0]["translation"] == "T1"


def test_jokes_are_left_out():
    assert captioned(["Nice view"], "joke") == []
    (scene,) = captioned(["Nice view", "Marduk"], "joke", "information")
    assert [t["text"] for t in scene["texts"]] == ["Marduk"]
    (scene,) = captioned([])
    assert scene["caption"] == "C"


def test_a_long_text_may_have_a_word_that_the_system_missed():
    words = [f"word{chr(97 + i)}{chr(110 + i % 12)}" for i in range(24)]
    screen = seen((" ".join([*words, "Zarpanitu"]), "English", TYPED))
    assert len(read(screen, ocr=words)["texts"]) == 1
