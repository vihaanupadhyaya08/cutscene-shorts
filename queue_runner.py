#!/usr/bin/env python3
"""
Works through queue.txt (one Drive or Creative-Commons YouTube link per line, optional "| Game Name").
Each run: if fewer than 24h of scheduled Shorts remain, download the next link,
generate + upload its Shorts (scheduled one per day), and record it in state.json.
"""
import datetime as dt, json, os, re, subprocess, sys, tempfile
from pathlib import Path

QUEUE, STATE, REPORT = Path("queue.txt"), Path("state.json"), Path("report.json")
now = dt.datetime.now(dt.timezone.utc)


def read_queue():
    items = []
    for line in QUEUE.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            url, _, game = line.partition("|")
            items.append((url.strip(), game.strip()))
    return items


class Refused(Exception):
    pass


def download_youtube(url, dest):
    """Only downloads videos that YouTube marks as Creative Commons. Returns a credit line."""
    import yt_dlp
    base = {"quiet": True, "noplaylist": True}
    if os.environ.get("YT_COOKIES"):               # optional, helps with the "not a bot" check
        cf = Path(tempfile.gettempdir()) / "yt_cookies.txt"
        cf.write_text(os.environ["YT_COOKIES"])
        base["cookiefile"] = str(cf)
    with yt_dlp.YoutubeDL(base) as y:
        info = y.extract_info(url, download=False)
    if "creative commons" not in (info.get("license") or "").lower():
        raise Refused("this video is not marked Creative Commons")
    opts = {**base, "outtmpl": str(dest / "input.%(ext)s"),
            "format": "bv*[height<=1080]+ba/b[height<=1080]", "merge_output_format": "mp4"}
    with yt_dlp.YoutubeDL(opts) as y:
        y.download([url])
    return (f'Original video: "{info.get("title")}" by {info.get("uploader")} '
            f'({info.get("webpage_url")}), used under a Creative Commons Attribution license.')


def download_direct(url, dest):
    """Plain file download for direct .mp4/.mkv/.mov links (no bot check)."""
    import urllib.request
    out = dest / "input.mp4"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(out, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    return [str(out)]


def download(url, dest):
    if re.search(r"\.(mp4|mkv|mov)(\?|$)", url, re.I) or "archive.org/download/" in url:
        return download_direct(url, dest), ""
    if "youtube.com" in url or "youtu.be" in url:
        credit = download_youtube(url, dest)
        return sorted(str(p) for p in dest.rglob("*") if p.suffix.lower() in (".mp4", ".mkv", ".mov")), credit
    import gdown
    if "/folders/" in url:
        gdown.download_folder(url, output=str(dest), quiet=True)
    else:
        m = re.search(r"/d/([\w-]+)", url) or re.search(r"[?&]id=([\w-]+)", url)
        if m:
            gdown.download(id=m.group(1), output=str(dest / "input.mp4"), quiet=True)
        else:
            gdown.download(url, str(dest / "input.mp4"), quiet=True)
    return sorted(str(p) for p in dest.rglob("*") if p.suffix.lower() in (".mp4", ".mkv", ".mov")), ""


def main():
    state = json.loads(STATE.read_text()) if STATE.exists() else {"done": [], "busy_until": None}
    state.setdefault("progress", {})
    busy = dt.datetime.fromisoformat(state["busy_until"]) if state["busy_until"] else None
    if busy and busy - now > dt.timedelta(hours=24):
        print(f"Shorts already scheduled until {busy:%Y-%m-%d %H:%M} UTC. Nothing to do.")
        return 0

    todo = [i for i in read_queue() if i[0] not in state["done"]]
    if not todo:
        print("Queue is empty. Add more Drive links to queue.txt.")
        return 0
    tmp_ctx = tempfile.TemporaryDirectory()
    tmp = tmp_ctx.name
    videos, credit, url, game = [], "", None, ""
    for url, game in todo:
        print(f"Processing: {url}")
        try:
            videos, credit = download(url, Path(tmp))
        except Refused as ex:                      # skip links we are not allowed to use
            print(f"  Skipped: {ex}.")
            state["done"].append(url)
            STATE.write_text(json.dumps(state, indent=2))
            continue
        except Exception as ex:
            print(f"  Download failed: {ex}")
            return 1
        break
    if not videos:
        print("No usable video found (Drive links must be shared as 'Anyone with the link').")
        return 1
    with tmp_ctx:
        cmd = [sys.executable, "shorts_generator.py", *videos,
               "--count", os.environ.get("COUNT", "auto"), "--per-run", os.environ.get("PER_RUN", "6"),
               "--skip", str(state.setdefault("progress", {}).get(url, 0)), "--music-dir", "music", "--upload",
               "--daily-at", os.environ.get("PUBLISH_TIME", "15:00"),
               "--timezone", os.environ.get("TZNAME", "Asia/Kolkata"), "--report", str(REPORT)]
        if game:
            cmd += ["--game", game]
        if credit:
            cmd += ["--credit", credit]
        if busy and busy > now:
            cmd += ["--after", busy.isoformat()]   # continue right after the last scheduled Short
        rc = subprocess.run(cmd).returncode

    report = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    if report.get("uploaded", 0) > 0:        # at least one Short is scheduled: this link is done
        state["busy_until"] = report["last_slot_utc"]
        if report.get("end", 0) < report.get("total", 0):     # more good clips left in this link
            state["progress"][url] = report["end"]
            print(f"Batch done: {report['end']} of {report['total']} clips. More follow on the next runs.")
        else:
            state["done"].append(url)
            state["progress"].pop(url, None)
            print("This link is finished.")
        STATE.write_text(json.dumps(state, indent=2))
        print(f"Shorts are scheduled until {state['busy_until']}.")
    else:
        print("Nothing was uploaded; this link stays in the queue and will be retried.")
    return rc


if __name__ == "__main__":
    sys.exit(main())
