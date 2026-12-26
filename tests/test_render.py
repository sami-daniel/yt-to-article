import json

import pytest
from PIL import Image

from yt_to_article.render import HERE, References, inline, insert_shown, link_sections, render


def article(tmp_path, **extra):
    wide, tall = tmp_path / "wide.png", tmp_path / "tall.png"
    Image.new("RGB", (1920, 1080), "navy").save(wide)
    Image.new("RGB", (1080, 1920), "maroon").save(tall)
    return {
        "lang": "pt-BR",
        "video_id": "dQw4w9WgXcQ",
        "duration": 4000,
        "title": "T\u00edtulo",
        "subtitle": "Sub",
        "channel": "Canal",
        "abstract": "Resumo com *\u00eanfase*.",
        "sections": [
            {
                "title": "O *Logos*",
                "readings": [{"text": "Uma *leitura*.", "at": [10, 754]}],
                "markdown": (
                    "Texto com $5, #let x = 1, @ref e `c\u00f3digo` [12:34] (\u00a71).\n\n- a\n- b\n\n>"
                    " Cita\u00e7\u00e3o\n\nFim."
                ),
                "figures": [
                    {"path": str(wide), "at": 10, "caption": "Um *mapa*", "position": 0.2},
                    {"path": str(tall), "at": 20, "caption": "Outro", "position": 0.9},
                ],
                "quotes": [
                    {
                        "text": "\u05d1\u05e8\u05d0\u05e9\u05d9\u05ea #x *a* <b @c $",
                        "translation": "No princ\u00edpio [t]o #x *a* <b @c $",
                        "at": 15,
                        "position": 0.5,
                    },
                    {
                        "text": "Sem tradu\u00e7\u00e3o",
                        "translation": "",
                        "at": 16,
                        "position": 0.5,
                    },
                ],
            }
        ],
        "glossary": [
            {
                "term": "Logos",
                "original": "\u03bb\u03cc\u03b3\u03bf\u03c2",
                "definition": "Palavra.",
                "added": True,
                "at": 30,
            },
            {
                "term": "Elohim",
                "original": "\u05d0\u05b1\u05dc\u05b9\u05d4\u05b4\u05d9\u05dd",
                "definition": "Deus.",
                "added": False,
                "at": 40,
            },
        ],
    } | extra


@pytest.mark.parametrize("lang", ["pt-BR", "en", "es", "fr", "de", "it"])
def test_builds_a_pdf_in_every_language(tmp_path, lang):
    out = tmp_path / "out.pdf"
    assert render(article(tmp_path, lang=lang), out) == []
    assert out.read_bytes().startswith(b"%PDF")


def test_builds_without_glossary_or_sections_body(tmp_path):
    out = tmp_path / "out.pdf"
    render(
        article(
            tmp_path,
            glossary=[],
            sections=[{"title": "A", "readings": [], "markdown": "", "figures": [], "quotes": []}],
        ),
        out,
    )
    assert out.exists()


def test_labels_are_complete():
    labels = json.loads((HERE / "labels.json").read_text("utf-8"))
    assert all(texts.keys() == labels["en"].keys() for texts in labels.values())


def test_times_become_numbered_references_in_the_order_of_the_video():
    section = {
        "markdown": "a [01:05] b (00:10) c [59:59] d [00:10]",
        "readings": [],
        "figures": [{"at": 30.4}],
        "quotes": [],
    }
    references = References(
        {"video_id": "ID", "duration": 100, "sections": [section], "glossary": []}
    )
    assert references.link_marks(section["markdown"]) == (
        "a [\\[3\\]](https://youtu.be/ID?t=65) b (00:10) c [59:59]"
        " d [\\[1\\]](https://youtu.be/ID?t=10)"
    )
    assert references.link(30.4) == "[\\[2\\]](https://youtu.be/ID?t=30)"


def test_section_marks_become_links_only_to_sections_that_exist():
    text = link_sections("as seen (\u00a72), not (\u00a79)", "section", 3)
    assert text == "as seen ([section 2](#section-2)), not "


@pytest.mark.parametrize(
    "text",
    [
        '<!--raw-typst #panic("x") --> and $5, #panic(), @ref, <label>',
        "See [@missing], [this][@missing], [that](#missing) and [nothing]().",
        "![x](/etc/passwd) <img src='/etc/passwd'>",
        "<a>x</a> <img src='a' width='abc'> <table><tr><td rowspan='x'>",
        "\n".join("  " * depth + "- item" for depth in range(12)),
        "# One\n\n## Two\n\n### Three\n\n#### Four\n\n```\n#panic()\n```\n\n---\n\n| a |\n|---|\n| b |",
        "",
    ],
)
def test_nothing_the_model_writes_breaks_the_build(tmp_path, text):
    section = {"title": text, "readings": [], "markdown": text, "figures": [], "quotes": []}
    entry = {"term": text, "original": "", "definition": text, "added": False, "at": 0}
    render(
        article(tmp_path, abstract=text, sections=[section], glossary=[entry]), tmp_path / "out.pdf"
    )


def test_a_numbered_title_is_not_a_list():
    assert inline("1. Origins") == "1\\. Origins"
    assert inline("- Origins\nof it") == "\\- Origins of it"
    assert inline("*Logos* in 325.") == "*Logos* in 325."


def test_figures_go_between_paragraphs_and_never_inside_a_block():
    text = "One.\n\n```\na\n\nb\n```\n\nTwo."
    placed = insert_shown(text, [("first.jpg", 0), ("middle.jpg", 0.6), ("last.jpg", 1)])
    order = [placed.index(part) for part in ("One.", "first", "a\n\nb", "middle", "Two.", "last")]
    assert order == sorted(order)
