from yt_to_article.transcript import (
    Block,
    add_screen,
    clock,
    correct,
    count_words,
    first_mention,
    group,
    is_mishearing,
    is_plausible_script,
    source_text,
    tidy_times,
    to_blocks,
    unsupported,
    without_labels,
    without_variants,
)


def spoken(count, every=10):
    return [[i * 0.5, f"w{i}. " if i % every == every - 1 else f"w{i} "] for i in range(count)]


def test_clock():
    assert clock(65.9) == "01:05"
    assert clock(3725) == "1:02:05"


def test_blocks_keep_every_word_and_end_on_a_sentence():
    words = spoken(1000)
    blocks = to_blocks(words)
    assert " ".join(b.text for b in blocks) == "".join(w for _, w in words).strip()
    assert all(b.text.endswith(".") for b in blocks)


def test_blocks_are_cut_even_without_punctuation():
    blocks = to_blocks([[i, "word "] for i in range(1000)], size=100)
    assert max(b.words for b in blocks) == 200


def test_groups_are_balanced_and_complete():
    blocks = to_blocks(spoken(5000))
    groups = group(blocks, 1100)
    assert [b for g in groups for b in g] == blocks
    sizes = [sum(b.words for b in g) for g in groups]
    assert len(groups) == 5 and max(sizes) < 1300


def test_source_text_shows_the_time():
    assert source_text([Block(61, "Hello.")]) == "[01:01] Hello."


def test_mishearing_accepts_close_sounds_only():
    assert is_mishearing("Calfman", "Kaufmann")
    assert is_mishearing("homo usios", "homoousios")
    assert not is_mishearing("logos", "logos")
    assert not is_mishearing("word", "logos")
    assert not is_mishearing("the emperor", "Constantine")
    assert is_mishearing("William Hewell", "William Whewell")
    assert not is_mishearing("William Hewell", "William Nicholson")
    assert not is_mishearing("exode", "isode")
    assert not is_mishearing("anions", "anion")
    assert not is_mishearing("George J. Stoney", "George Johnstone Stoney")
    assert is_mishearing("Godel", "G\u00f6del") and not is_mishearing("G\u00f6del", "g\u00f6del")
    assert is_mishearing("Descarte", "Descartes") and not is_mishearing("creed", "creeds")
    assert is_mishearing("Kekelian", "Caecilian")
    assert is_mishearing("\u8001\u7d2b", "\u8001\u5b50") and not is_mishearing(
        "\u5b54\u5b50", "\u8001\u5e08"
    )


def test_correct_leaves_the_right_form_alone():
    blocks = [
        Block(0, "\u4e9a\u91cc\u58eb\u591a\u5fb7\u662f\u3002\u4e9a\u91cc\u58eb\u591a\u8bf4\u3002")
    ]
    assert correct(blocks, "\u4e9a\u91cc\u58eb\u591a", "\u4e9a\u91cc\u58eb\u591a\u5fb7") == 1
    assert "\u5fb7\u5fb7" not in blocks[0].text
    blocks = [Block(0, "San Agustin and Agustin.")]
    correct(blocks, "Agustin", "San Agustin")
    assert blocks[0].text == "San Agustin and San Agustin."


def test_korean_particles():
    assert (
        first_mention(
            [Block(5, "\ud558\uc774\ub370\uac70\ub294 \ucca0\ud559\uc790")],
            "\ud558\uc774\ub370\uac70",
        )
        == 5
    )


def test_correct_replaces_whole_words_in_any_case():
    blocks = [Block(0, "Manolatry, or manolatry. Manolatrys stay.")]
    assert correct(blocks, "manolatry", "monolatry") == 2
    assert blocks[0].text == "monolatry, or monolatry. Manolatrys stay."


def test_first_mention():
    blocks = [Block(0, "Nothing."), Block(30, "The Logos is here.")]
    assert first_mention(blocks, "logos") == 30
    assert first_mention(blocks, "ousia") is None


def test_unsupported_finds_new_names_and_numbers():
    source = "Barth spoke in Basel in 1935."
    assert unsupported("Em Basel, em 1935, o te\u00f3logo Barth falou [12:34].", source) == []
    assert unsupported("Em 1941 o te\u00f3logo Bultmann falou.", source) == ["1941", "Bultmann"]
    assert unsupported("Depois, Jo\u00e3o falou.", source, ["Jo\u00e3o"]) == []


def test_script_needs_another_alphabet_and_one_greek_accent():
    assert is_plausible_script("\u1f04\u03bd\u03bf\u03b4\u03bf\u03c2")
    assert is_plausible_script("\u05d0\u05b1\u05dc\u05b9\u05d4\u05b4\u05d9\u05dd")
    assert not is_plausible_script("\u1f04\u03bd\u03c9\u03b4\u03cc\u03c2")
    assert not is_plausible_script("anodos")


def test_without_variants():
    terms = [
        {"term": t, "person": False}
        for t in ("anion", "anions", "stoichions", "Praktische Vernunft", "Vernunft")
    ]
    terms += [{"term": t, "person": True} for t in ("Michael Faraday", "Faraday", "Moses")]
    kept = ["anion", "stoichions", "Praktische Vernunft", "Vernunft", "Michael Faraday", "Moses"]
    assert [t["term"] for t in without_variants(terms)] == kept


def test_only_real_times_stay_and_once_per_paragraph():
    blocks = [Block(10, ""), Block(65, "")]
    assert tidy_times("A [00:10] b [00:10] c [00:11].\n\nC (01:05).", blocks) == (
        "A [00:10] b c.\n\nC [01:05]."
    )
    assert tidy_times("A [00:10, 01:05].", blocks) == "A [00:10] [01:05]."
    assert tidy_times("A. [00:10] (\u00a72) B a.C. [01:05]", blocks) == (
        "A [00:10] (\u00a72). B a.C. [01:05]."
    )
    text = "Use arr[0] and m[1][2], see Matthew (5:17), in [1935]."
    assert tidy_times(text, blocks) == text


def test_chinese_and_japanese_have_no_spaces():
    text = "\u4eca\u5929\u6211\u4eec\u8bb2\u4e09\u4f4d\u4e00\u4f53\u7684\u610f\u601d\u3002"
    blocks = to_blocks([[0, c] for c in text])
    assert blocks[0].text == text
    assert first_mention(blocks, "\u4e09\u4f4d\u4e00\u4f53") == 0
    assert count_words(text * 100) >= 600


def test_a_chapter_starts_a_block_at_the_nearest_sentence():
    blocks = to_blocks(spoken(300), breaks=[0, 24.6, 80])
    assert [b.start for b in blocks if b.start in (25.0, 80.0)] == [25.0, 80.0]
    assert sum(b.words for b in blocks) == 300


def test_original_script_in_any_alphabet_but_never_with_latin_letters():
    good = (
        "\u0438\u043a\u043e\u043d\u0430",
        "\u05d7\u05e1\u05d3",
        "\u0643\u0644\u0627\u0645",
        "\u0927\u0930\u094d\u092e",
        "\u9053",
        "\u10e6\u10db\u10d4\u10e0\u10d7\u10d8",
    )
    assert all(map(is_plausible_script, good))
    # Latin letters with marks, a typographic apostrophe, and a Cyrillic word that ends in a Latin
    # letter.
    assert not any(
        map(
            is_plausible_script,
            ("\u1e25esed", "l\u2019\u00eatre", "\u0438\u043a\u043e\u043da", "...", ""),
        )
    )


def test_sentences_and_names_in_other_alphabets():
    words = [[i, "\u0643\u0644\u0645\u0629 "] for i in range(59)] + [
        [59, "\u0645\u0627\u0630\u0627\u061f "],
        [60, "\u0646\u0639\u0645 "],
    ]
    assert [b.start for b in to_blocks(words)] == [0, 60]
    assert unsupported("A cidade de \u0141\u00f3d\u017a e o \u0418\u0432\u0430\u043d.", "x") == [
        "\u0141\u00f3d\u017a",
        "\u0418\u0432\u0430\u043d",
    ]
    assert (
        first_mention(
            [Block(5, "\u042d\u0442\u043e \u0438\u043a\u043e\u043d\u0430.")],
            "\u0418\u043a\u043e\u043d\u0430",
        )
        == 5
    )


def test_screen_texts_join_the_speech_of_their_moment():
    blocks = [Block(0, "One."), Block(30, "Two.")]
    texts = [{"text": "Mesha Stele"}, {"text": "A letter", "printed": True}]
    add_screen(blocks, [{"at": 29, "texts": texts[:1]}, {"at": 90, "texts": texts[1:]}])
    assert source_text(blocks) == (
        "[00:00] One.\nON SCREEN: Mesha Stele\n\n[00:30] Two.\nON SCREEN (PRINTED): A letter"
    )
    assert first_mention(blocks, "Mesha") == 0
    assert blocks[0].words == 1
    add_screen(blocks, [])
    assert source_text(blocks) == "[00:00] One.\n\n[00:30] Two."


def test_labels_of_the_screen_are_dropped():
    assert without_labels("ON SCREEN: 4Q41 is old.") == "4Q41 is old."
    assert without_labels("It says so [ON SCREEN]. Or (ON SCREEN).") == "It says so. Or."
    assert without_labels("ON SCREEN (PRINTED): May he hear.") == "May he hear."
