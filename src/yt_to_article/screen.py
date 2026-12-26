"""What the video shows: pick one frame for each different picture and prepare it for the model."""

import io
import re
import subprocess
from collections import Counter

import numpy as np
from PIL import Image

STEP = 2.5
MAX_SCENES = 120
MIN_GAP = 45
# Distance between two image fingerprints. Measured on a lecture: a speaker who moves, or a slide
# that gets one more line, stays under 0.25. Another picture or another slide is over 0.35.
SAME_PICTURE = 0.3


def _sample(video, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    # Not the fps filter: it keeps the last frame of each window, so times drift by up to one step.
    chosen = f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{STEP})',showinfo"
    done = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-hide_banner",
            "-i",
            str(video),
            "-an",
            "-vf",
            chosen,
            "-fps_mode",
            "passthrough",
            "-q:v",
            "2",
            str(outdir / "%05d.jpg"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    times = [float(x) for x in re.findall(r"pts_time:\s*([\d.]+)", done.stderr)]
    return list(zip(times, sorted(outdir.glob("*.jpg")), strict=True))


def _vision(path, request):
    import Vision
    from Foundation import NSURL

    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(
        NSURL.fileURLWithPath_(str(path)), None
    )
    ok, _ = handler.performRequests_error_([request], None)
    return (request.results() or []) if ok else []


def _fingerprint(path):
    import Vision

    request = Vision.VNGenerateImageFeaturePrintRequest.alloc().init()
    # The scale of the distances depends on the revision.
    request.setRevision_(Vision.VNGenerateImageFeaturePrintRequestRevision2)
    found = _vision(path, request)
    return np.frombuffer(bytes(found[0].data()), dtype=np.float32) if found else None


def read_text(path):
    import Vision

    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setAutomaticallyDetectsLanguage_(True)
    return [
        r.topCandidates_(1)[0].string() for r in _vision(path, request) if r.confidence() >= 0.5
    ]


def _is_blend(before, frame, after):
    """True for a frame in the middle of a fade from one picture to the next."""
    span = after - before
    share = float(((frame - before) * span).sum() / max(1.0, (span * span).sum()))
    rest = np.abs(before + share * span - frame).mean()
    nearest = min(np.abs(frame - before).mean(), np.abs(frame - after).mean())
    return 0.1 < share < 0.9 and rest < 0.6 * nearest


def _small(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L").resize((64, 36)), dtype=float)


def _distance(a, b):
    return float(np.linalg.norm(a - b))


def scenes(video, workdir, on_step):
    """One frame for each different picture, as [{"at", "path", "text", "frames"}].

    Returns the scenes and how many were left out.
    """
    runs, last = [], None
    frames = _sample(video, workdir / "frames")
    for time, path in frames:
        on_step(1 / len(frames))
        small, print_ = _small(path), _fingerprint(path)
        if print_ is None or small.std() < 8:
            last = None
            continue

        frame = {"at": time, "path": path, "small": small, "print": print_}
        if last is not None and _distance(last, print_) < SAME_PICTURE:
            runs[-1].append(frame)
        else:
            runs.append([frame])

        last = print_

    kept = []
    for i, run in enumerate(runs):
        between = 0 < i < len(runs) - 1 and len(run) == 1
        if between and _is_blend(
            runs[i - 1][-1]["small"], run[0]["small"], runs[i + 1][0]["small"]
        ):
            continue

        # Captions come and go and slides build up, so the frame with most text is the complete one.
        for frame in run:
            frame["text"] = read_text(frame["path"])

        best = max(run, key=lambda f: sum(map(len, f["text"])))
        # A camera that moves over one picture gives a new frame at every step.
        moving = kept and not best["text"] and not kept[-1]["text"]
        if moving and best["at"] - kept[-1]["at"] < 12:
            continue

        if all(_distance(best["print"], k["print"]) >= SAME_PICTURE for k in kept):
            kept.append(best | {"at": run[0]["at"], "frames": len(run)})

    room = _room_words(kept)
    for scene in kept:
        scene["text"] = [t for t in scene["text"] if not set(_words(t)) <= room]

    chosen = thin_out(kept, MAX_SCENES)
    return (
        [{key: scene[key] for key in ("at", "path", "text", "frames")} for scene in chosen],
        len(kept) - len(chosen),
    )


def _words(text):
    return re.findall(r"\w{3,}", text.lower())


def _room_words(scenes):
    """Words that keep coming back belong to the room, such as a book on the shelf."""
    counts = Counter(w for s in scenes for w in {w for t in s["text"] for w in _words(t)})
    return {w for w, n in counts.items() if n > max(4, len(scenes) / 4)}


def thin_out(items, limit):
    """At most `limit` items, evenly spread."""
    if len(items) <= limit:
        return items

    return [items[round(i * (len(items) - 1) / max(1, limit - 1))] for i in range(limit)]


def _same_text(a, b):
    a, b = ({w.lower() for line in f["text"] for w in re.findall(r"\w{3,}", line)} for f in (a, b))
    return bool(a and b) and len(a & b) / min(len(a), len(b)) >= 0.7


def spread(chosen, limit):
    """One picture per moment and per slide, and the ones that have a text before the others.

    A drawing in progress gives many, the one with most text is complete. Of two with the same text,
    the one that stayed longer is the better picture, the other may be a fade.
    """
    kept = []
    for figure in sorted(chosen, key=lambda f: (-sum(map(len, f["text"])), -f["frames"], -f["at"])):
        if all(abs(figure["at"] - k["at"]) >= MIN_GAP and not _same_text(figure, k) for k in kept):
            kept.append(figure)

    kept.sort(key=lambda f: f["at"])
    named = thin_out([f for f in kept if f["text"]], limit)
    others = [f for f in kept if not f["text"]]
    room = limit - len(named)
    return sorted(named + (thin_out(others, room) if room else []), key=lambda f: f["at"])


def crop(path, box, target):
    """Save the part of the frame inside `box`, given as top, left, bottom, right from 0 to 1000."""
    with Image.open(path) as image:
        top, left, bottom, right = (
            [min(1000, max(0, side)) for side in box] if len(box) == 4 else [0, 0, 1000, 1000]
        )
        if bottom - top >= 200 and right - left >= 100:
            margin = 5
            image = image.crop(
                (
                    max(0, left - margin) * image.width // 1000,
                    max(0, top - margin) * image.height // 1000,
                    min(1000, right + margin) * image.width // 1000,
                    min(1000, bottom + margin) * image.height // 1000,
                )
            )

        image.save(target, quality=92)


def encode(path, side=1280):
    with Image.open(path) as image:
        image.thumbnail((side, side))
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, "JPEG", quality=85)

    return buffer.getvalue()
