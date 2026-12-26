from yt_to_article.spelling import misspelled


def test_finds_invented_words_only():
    text = (
        "O comportamento inadequrente dos donatistas, um *traditor*, \u00e9 visto em Niceia ao"
        " derrub\u00e1-lo."
    )
    assert misspelled(text, "donatistas", "pt-BR") == ["inadequrente"]


def test_unknown_language_is_skipped():
    assert misspelled("qwertyzz", "", "xx") == []
