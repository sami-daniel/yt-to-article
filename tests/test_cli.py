import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from yt_to_article import cli, screen, youtube
from yt_to_article.errors import AppError
from yt_to_article.llm import NoUsableReply


class FakeSteps:
    def __getattr__(self, name):
        return lambda *args, **kwargs: None


@pytest.mark.parametrize(
    "error", [AppError("bot check"), subprocess.CalledProcessError(1, "ffmpeg: bot check")]
)
def test_article_survives_a_video_that_cannot_be_read(tmp_path, monkeypatch, error):
    def refuse(*args):
        raise error

    monkeypatch.setattr(youtube, "download_video", refuse)
    work, notices = cli.Workdir(tmp_path), []
    model = SimpleNamespace(name="model")
    assert cli.screen_step(work, {"id": "x"}, model, FakeSteps(), notices) == []
    assert "bot check" in notices[0]
    assert not list(tmp_path.glob("screen-*"))


def test_pictures_that_could_not_be_read_are_tried_again(tmp_path, monkeypatch):
    def fail(*args):
        raise NoUsableReply("cut")

    scene = {"at": 1, "path": tmp_path / "a.jpg", "text": [], "frames": 1}
    monkeypatch.setattr(youtube, "download_video", lambda *args: tmp_path / "video.mp4")
    monkeypatch.setattr(screen, "scenes", lambda *args: ([scene], 0))
    monkeypatch.setattr(cli.article, "read_screen", fail)
    notices, model = [], SimpleNamespace(name="model")
    cli.screen_step(cli.Workdir(tmp_path), {"id": "x"}, model, FakeSteps(), notices)
    assert notices and not list(tmp_path.glob("screen-*"))


def test_a_new_folder_and_a_new_pdf(tmp_path):
    cli.check_output(tmp_path / "articles")
    assert (tmp_path / "articles").is_dir()
    cli.check_output(tmp_path / "other" / "a.pdf")
    assert (tmp_path / "other").is_dir() and not Path(tmp_path / "other" / "a.pdf").exists()
