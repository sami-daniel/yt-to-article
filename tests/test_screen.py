import numpy as np
from PIL import Image

from yt_to_article.screen import _is_blend, _room_words, crop, spread, thin_out


def figure(at, *text):
    return {"at": at, "text": list(text), "frames": 1}


def test_spread_keeps_the_most_complete_picture_of_each_moment():
    drawing = [figure(130 + 5 * i, "word" * i) for i in range(8)]
    assert spread([*drawing, figure(400)], 12) == [drawing[7], figure(400)]


def test_spread_drops_the_same_slide_shown_again():
    first, again, other = (
        figure(10, "Donatists", "Arians"),
        figure(900, "Donatists"),
        figure(1500, "Nicaea"),
    )
    assert spread([first, again, other], 12) == [first, other]


def test_spread_prefers_pictures_with_a_text():
    plain = [figure(100 * i) for i in range(5)]
    named = [figure(1000, "Mesha Stele"), figure(1100, "Kuntillet Ajrud")]
    assert spread([*plain, *named], 3) == [plain[0], *named]
    assert spread([*plain, *named], 1) == [named[0]]


def test_spread_prefers_the_picture_that_stayed_to_its_fade():
    steady, fade = figure(5, "Mesha Stele") | {"frames": 9}, figure(30, "Mesha Stele")
    assert spread([steady, fade], 12) == [steady]


def test_thin_out_keeps_both_ends():
    assert thin_out(list(range(9)), 3) == [0, 4, 8]
    assert thin_out([1, 2], 3) == [1, 2]


def test_a_fade_is_told_from_a_picture():
    rng = np.random.default_rng(1)
    before, after, other = rng.uniform(0, 255, (3, 36, 64))
    assert _is_blend(before, 0.6 * before + 0.4 * after, after)
    assert not _is_blend(before, other, after)
    assert not _is_blend(before, after, after)


def test_crop_falls_back_to_the_whole_frame(tmp_path):
    source, target = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGB", (1000, 500)).save(source)
    crop(source, [100, 200, 600, 500], target)
    assert Image.open(target).size == (310, 255)
    for useless in ([940, 0, 1000, 340], [], [500, 500, 100, 100], [0, 0, 1000, 1000]):
        crop(source, useless, target)
        assert Image.open(target).size == (1000, 500)


def test_words_of_the_room_are_told_from_captions():
    scenes = [{"text": ["SALEM WITCH", f"Caption{i}"]} for i in range(10)]
    assert _room_words(scenes) == {"salem", "witch"}
    assert _room_words(scenes[:3]) == set()
