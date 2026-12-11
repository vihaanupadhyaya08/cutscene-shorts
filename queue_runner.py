#!/usr/bin/env python3
"""
Works through queue.txt (one Drive link per line, optional "| Game Name").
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


def download(url, dest):
    import gdown
    if "/folders/" in url:
        gdown.download_folder(url, output=str(dest), quiet=True)
    else:
        m = re.search(r"/d/([\w-]+)", url) or re.search(r"[?&]id=([\w-]+)", url)
        if m:
            gdown.download(id=m.group(1), output=str(dest / "input.mp4"), quiet=True)
        else:
            gdown.download(url, str(dest / "input.mp4"), quiet=True)
    return sorted(str(p) for p in dest.rglob("*") if p.suffix.lower() in (".mp4", ".mkv", ".mov"))


def main():
    state = json.loads(STATE.read_text()) if STATE.exists() else {"done": [], "busy_until": None}
    busy = dt.datetime.fromisoformat(state["busy_until"]) if state["busy_until"] else None
    if busy and busy - now > dt.timedelta(hours=24):
        print(f"Shorts already scheduled until {busy:%Y-%m-%d %H:%M} UTC. Nothing to do.")
        return 0

    todo = [i for i in read_queue() if i[0] not in state["done"]]
    if not todo:
        print("Queue is empty. Add more Drive links to queue.txt.")
        return 0
    url, game = todo[0]
    print(f"Processing: {url}")

    with tempfile.TemporaryDirectory() as tmp:
        videos = download(url, Path(tmp))
        if not videos:
            print("Download failed or no video found (is the link shared as 'Anyone with the link'?).")
            return 1
        cmd = [sys.executable, "shorts_generator.py", *videos,
               "--count", os.environ.get("COUNT", "3"), "--music-dir", "music", "--upload",
               "--daily-at", os.environ.get("PUBLISH_TIME", "15:00"),
               "--timezone", os.environ.get("TZNAME", "Asia/Kolkata"), "--report", str(REPORT)]
        if game:
            cmd += ["--game", game]
        if busy and busy > now:
            cmd += ["--after", busy.isoformat()]   # continue right after the last scheduled Short
        rc = subprocess.run(cmd).returncode

    report = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    if report.get("uploaded", 0) > 0:        # at least one Short is scheduled: this link is done
        state["done"].append(url)
        state["busy_until"] = report["last_slot_utc"]
        STATE.write_text(json.dumps(state, indent=2))
        print(f"Done. Next batch starts when Shorts run low (scheduled until {state['busy_until']}).")
    else:
        print("Nothing was uploaded; this link stays in the queue and will be retried.")
    return rc


if __name__ == "__main__":
    sys.exit(main())
