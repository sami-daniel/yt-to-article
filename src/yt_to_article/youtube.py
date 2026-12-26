import shutil
import time
from pathlib import Path

import yt_dlp
from yt_dlp.extractor.youtube import YoutubeIE
from yt_dlp.utils import DownloadError

from .errors import AppError

AUDIO = "bestaudio[protocol=https]/bestaudio/best"
VIDEO = "bv[height<=720][vcodec^=avc1][protocol=https]/bv*[height<=720]/b"
KNOWN_ERRORS = {
    "confirm your age": "the video is age-restricted",
    "not a bot": "YouTube asked for a bot check, wait a while and try again",
    "rate-limited": "YouTube is rate-limiting this connection, try again in an hour",
    "Private video": "the video is private",
    "not available in your country": "the video is blocked in your country",
}


class _Quiet:
    def debug(self, msg):
        pass

    info = warning = error = debug


def _run(url, download, **extra):
    node = shutil.which("node")
    if not node:
        raise AppError("yt-dlp needs Node.js 22 or newer on PATH to read YouTube")

    opts = {
        "logger": _Quiet(),
        "noprogress": True,
        "color": "never",
        "noplaylist": True,
        "js_runtimes": {"node": {"path": node}},
        "socket_timeout": 20,
        "retries": 5,
        "overwrites": True,
        **extra,
    }
    for attempt in range(3):
        try:
            # A new extraction signs new stream URLs, which is what clears a 403.
            with yt_dlp.YoutubeDL(opts) as ydl:
                return ydl.extract_info(url, download=download)
        except DownloadError as exc:
            msg = str(exc)
            if "HTTP Error 403" in msg and attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue

            reason = next((text for key, text in KNOWN_ERRORS.items() if key in msg), None)
            raise AppError(reason or msg.removeprefix("ERROR: ")) from exc


def video_id(url):
    return YoutubeIE.get_temp_id(url)


def probe(url):
    info = _run(url, False, extract_flat="in_playlist")
    if info.get("_type") == "playlist":
        raise AppError("this link is a playlist or a channel, pass the link of one video")

    if info.get("extractor_key") != "Youtube":
        raise AppError("this is not a YouTube video link")

    if info.get("live_status") in ("is_live", "is_upcoming", "post_live"):
        raise AppError("live videos are not supported until the recording is published")

    if not info.get("duration"):
        raise AppError("YouTube did not report the duration of this video")

    return {
        "id": info["id"],
        "title": info["title"],
        "channel": info.get("channel") or info.get("uploader") or "",
        "description": info.get("description") or "",
        "duration": int(info["duration"]),
        "language": info.get("language"),
        "chapters": [
            {"start": c["start_time"], "title": c["title"]} for c in info.get("chapters") or []
        ],
    }


def _fetch(video_id, fmt, stem, on_progress, **extra):
    def hook(d):
        total = d.get("total_bytes") or d.get("total_bytes_estimate")
        if total:
            on_progress(d.get("downloaded_bytes", 0) / total)

    info = _run(
        f"https://www.youtube.com/watch?v={video_id}",
        True,
        format=fmt,
        paths={"home": str(stem.parent)},
        outtmpl={"default": f"{stem.name}.%(ext)s"},
        progress_hooks=[hook],
        **extra,
    )
    return Path(info["requested_downloads"][0]["filepath"])


def download_audio(video_id, workdir, on_progress):
    return _fetch(
        video_id,
        AUDIO,
        workdir / "audio",
        on_progress,
        postprocessors=[{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
        postprocessor_args={"extractaudio": ["-ar", "16000", "-ac", "1"]},
    )


def download_video(video_id, workdir, on_progress):
    return _fetch(video_id, VIDEO, workdir / "video", on_progress)
