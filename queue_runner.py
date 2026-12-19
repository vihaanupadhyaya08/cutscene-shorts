#!/usr/bin/env python3
"""
Works through queue.txt (one Drive / direct mp4 / Creative-Commons YouTube link per line,
optional "| Game Name"). Up to POOL_SIZE links are analysed together, their best clips are
mixed (round-robin, so consecutive days come from different videos), and PER_RUN Shorts are
uploaded per run, one publish slot per day. Progress lives in state.json; status.md lists
which videos are processed.
"""
import datetime as dt, hashlib, json, os, re, shutil, subprocess, sys, tempfile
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


CACHE = Path("video_cache")
VIDEO_EXT = (".mp4", ".mkv", ".mov")


def cache_dir(url):
    return CACHE / hashlib.sha1(url.encode()).hexdigest()[:12]


def download(url, dest):
    """Download each video only once. Later runs reuse the saved copy, so Google Drive and
    YouTube are not hit again and again (which is what triggers their download limits)."""
    d = cache_dir(url)
    found = lambda: sorted(str(p) for p in d.rglob("*") if p.suffix.lower() in VIDEO_EXT)
    if d.exists() and found():
        credit = (d / "credit.txt").read_text() if (d / "credit.txt").exists() else ""
        print("  (using the saved copy of this video)")
        return found(), credit
    d.mkdir(parents=True, exist_ok=True)
    try:
        videos, credit = fetch(url, d)
    except Exception as ex:
        shutil.rmtree(d, ignore_errors=True)
        if "public link" in str(ex) or "permission" in str(ex).lower():
            print("  Google Drive refused the download. Check the file is shared as 'Anyone with the link' "
                  "(Viewer). If it was working before, Google has paused downloads of this file for a day: "
                  "make a copy of it in Drive and use the copy's link instead.")
        raise
    if videos:
        (d / "credit.txt").write_text(credit)
    else:
        shutil.rmtree(d, ignore_errors=True)
    return videos, credit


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


def fetch(url, dest):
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


POOL_SIZE = int(os.environ.get("POOL_SIZE", "5"))     # videos analysed together
PER_RUN = int(os.environ.get("PER_RUN", "10"))        # Shorts scheduled per daily run
MAX_AHEAD_DAYS = int(os.environ.get("MAX_AHEAD_DAYS", "60"))   # pause when this far ahead is scheduled
COUNT = os.environ.get("COUNT", "auto")


def gen(*args):
    return subprocess.run([sys.executable, "shorts_generator.py", *args]).returncode


def interleave(lists):
    """Round-robin: best clip of every video first, then the second best, and so on."""
    out, r = [], 0
    while any(r < len(l) for l in lists):
        out += [l[r] for l in lists if r < len(l)]
        r += 1
    return out


def build_pool(state, todo):
    items, per_item = [], []
    for url, game in todo[:POOL_SIZE]:
        print(f"Analysing: {url}")
        with tempfile.TemporaryDirectory() as tmp:
            try:
                videos, credit = download(url, Path(tmp))
            except Refused as ex:
                print(f"  Skipped: {ex}.")
                state["skipped"][url] = str(ex)
                state["done"].append(url)
                continue
            except Exception as ex:
                print(f"  Download failed (will retry on a later run): {ex}")
                continue
            if not videos:
                print("  No video found (Drive links must be shared as 'Anyone with the link').")
                continue
            an = Path(tempfile.gettempdir()) / "analysis.json"
            gen(*videos, "--analyze-json", str(an), "--count", COUNT,
                "--min-rating", os.environ.get("MIN_RATING", "2.5"), *(["--game", game] if game else []))
            data = json.loads(an.read_text()) if an.exists() else {}
            an.unlink(missing_ok=True)
        clips = [{"file": os.path.basename(v), "n": n, "s": s, "e": e, "score": sc}
                 for v, d in data.items() for n, s, e, sc in d["clips"]]
        game = game or next((d["game"] for d in data.values() if d["game"]), "")
        print("  clip ratings (0-10, relative within this video): "
              + ", ".join(f"{c['score'] * 10:.1f}" for c in sorted(clips, key=lambda c: -c["score"])))
        if not clips:
            print("  No good clips found in this video; skipping it.")
            state["skipped"][url] = "no good clips found"
            state["done"].append(url)
            continue
        clips.sort(key=lambda c: -c["score"])
        entries = [dict(c, i=len(items)) for c in clips]
        if os.environ.get("LORE", "on") != "off":      # one narrated "Did you know?" Short per video
            entries.insert(min(2, len(entries)), {"i": len(items), "lore": True})
        per_item.append(entries)
        items.append({"url": url, "game": game, "credit": credit})
    if not items:
        return None
    return {"items": items, "plan": interleave(per_item), "next": 0}


def write_status(state):
    pool = state.get("pool")
    posted = {}
    if pool:
        for k, e in enumerate(pool["plan"]):
            u = pool["items"][e["i"]]["url"]
            tot, got = posted.get(u, (0, 0))
            posted[u] = (tot + 1, got + (k < pool["next"]))
    rows = ["| Video | Status |", "|---|---|"]
    for url, game in read_queue():
        if url in state["skipped"]:
            st = f"Skipped ({state['skipped'][url]})"
        elif url in state["done"]:
            st = "Processed"
        elif url in posted:
            st = f"In progress: {posted[url][1]} of {posted[url][0]} Shorts uploaded"
        else:
            st = "Waiting"
        rows.append(f"| {url} {('(' + game + ')') if game else ''} | {st} |")
    sched = ""
    if state.get("busy_until"):                      # the remembered schedule: one Short per day
        from zoneinfo import ZoneInfo
        tzn = {"IST": "Asia/Kolkata"}.get(os.environ.get("TZNAME", "Asia/Kolkata").upper(),
                                          os.environ.get("TZNAME", "Asia/Kolkata"))
        last = dt.datetime.fromisoformat(state["busy_until"]).astimezone(ZoneInfo(tzn))
        nxt = last + dt.timedelta(days=1)
        sched = (f"**Last Short scheduled for:** {last:%a %d %b %Y, %H:%M %Z}  \n"
                 f"**Next Short will be scheduled for:** {nxt:%a %d %b %Y, %H:%M %Z}\n\n")
    recent = ""
    if state.get("recent"):
        from zoneinfo import ZoneInfo
        tzn2 = {"IST": "Asia/Kolkata"}.get(os.environ.get("TZNAME", "Asia/Kolkata").upper(),
                                           os.environ.get("TZNAME", "Asia/Kolkata"))
        lines = ["", "### Uploaded to YouTube (latest 10)", "", "| Short | Goes live |", "|---|---|"]
        for u in reversed(state["recent"][-10:]):
            live = dt.datetime.fromisoformat(u["live"]).astimezone(ZoneInfo(tzn2))
            lines.append(f"| [{u['title']}](https://youtube.com/shorts/{u['id']}) | {live:%a %d %b, %H:%M %Z} |")
        recent = "\n".join(lines) + "\n"
    text = "## Queue status\n\n" + sched + "\n".join(rows) + "\n" + recent
    Path("status.md").write_text(text)
    print("\n" + text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text)


def main():
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    state.setdefault("done", [])
    state.setdefault("busy_until", None)
    state.setdefault("skipped", {})
    state.setdefault("pool", None)
    try:
        return step(state)
    finally:
        STATE.write_text(json.dumps(state, indent=2))
        write_status(state)


def finish_pool(state, pool):
    state["done"] += [it["url"] for it in pool["items"] if it["url"] not in state["done"]]
    for it in pool["items"]:                          # finished: free the saved copy
        shutil.rmtree(cache_dir(it["url"]), ignore_errors=True)
    state["pool"] = None
    print("All videos in this pool are finished.")


def step(state):
    busy = dt.datetime.fromisoformat(state["busy_until"]) if state["busy_until"] else None
    if busy and busy - now > dt.timedelta(days=MAX_AHEAD_DAYS):
        print(f"Shorts already scheduled until {busy:%Y-%m-%d %H:%M} UTC. Nothing to do.")
        return 0

    pool = state["pool"]
    if not pool or pool["next"] >= len(pool["plan"]):
        todo = [i for i in read_queue() if i[0] not in state["done"]]
        if not todo:
            print("Queue is empty. Add more links to queue.txt.")
            return 0
        pool = state["pool"] = build_pool(state, todo)
        if not pool:
            print("Nothing usable in the next videos; will try again on the next run.")
            return 1
        print(f"Pool ready: {len(pool['items'])} videos, {len(pool['plan'])} clips mixed together.")

    with tempfile.TemporaryDirectory() as tmp:
        fails = state.setdefault("fails", {})
        paths, dead = {}, set()
        while True:      # download what this batch needs; a video that fails goes to the back of the line
            batch = pool["plan"][pool["next"]:pool["next"] + PER_RUN]
            new_dead = set()
            for i in sorted({e["i"] for e in batch} - dead - set(paths)):
                url = pool["items"][i]["url"]
                d = Path(tmp) / f"v{i}"
                d.mkdir(exist_ok=True)
                try:
                    videos, _ = download(url, d)
                    if not videos:
                        raise RuntimeError("no video found in the download")
                    paths[i] = {os.path.basename(v): v for v in videos}
                    fails.pop(url, None)
                except Exception as ex:
                    print(f"Download failed for {url}: {ex}")
                    fails[url] = fails.get(url, 0) + 1
                    new_dead.add(i)
            if not new_dead:
                break
            dead |= new_dead
            head, rest = pool["plan"][:pool["next"]], pool["plan"][pool["next"]:]
            pool["plan"] = head + [e for e in rest if e["i"] not in dead] + [e for e in rest if e["i"] in dead]
        for i in sorted(dead):                       # a video that failed 3 runs in a row is dropped
            url = pool["items"][i]["url"]
            if fails.get(url, 0) >= 3:
                print(f"Giving up on {url}: the download failed 3 runs in a row. Its remaining clips are skipped.")
                state["skipped"][url] = "download kept failing"
                if url not in state["done"]:
                    state["done"].append(url)
                fails.pop(url, None)
                pool["plan"] = pool["plan"][:pool["next"]] + [e for e in pool["plan"][pool["next"]:] if e["i"] != i]
        batch = [e for e in pool["plan"][pool["next"]:pool["next"] + PER_RUN] if e["i"] not in dead]
        if not batch:
            if pool["next"] >= len(pool["plan"]):
                finish_pool(state, pool)
                return 0
            print("The videos that are next could not be downloaded; will retry on the next run.")
            return 1
        jobs = []
        for e in batch:
            it = pool["items"][e["i"]]
            if e.get("lore"):                          # footage for the lore Short: this video's best clips
                best = sorted((c for c in pool["plan"] if c["i"] == e["i"] and not c.get("lore")),
                              key=lambda c: -c["score"])[:6]
                src = [{"video": paths[e["i"]][c["file"]], "s": c["s"], "e": c["e"]}
                       for c in best if c["file"] in paths[e["i"]]]
                jobs.append({"lore": True, "game": it["game"], "credit": it["credit"],
                             "tag": f"v{e['i']}_lore", "sources": src} if src else {"skip": True})
                continue
            v = paths[e["i"]].get(e["file"])
            jobs.append({"video": v, "n": e["n"], "s": e["s"], "e": e["e"], "score": e["score"],
                         "game": it["game"], "credit": it["credit"],
                         "tag": f"v{e['i']}_{Path(e['file']).stem}"} if v else {"skip": True})
        jp = Path(tmp) / "jobs.json"
        jp.write_text(json.dumps(jobs))
        cmd = ["--jobs", str(jp), "--music-dir", "music", "--upload",
               "--daily-at", os.environ.get("PUBLISH_TIME", "15:00"),
               "--timezone", os.environ.get("TZNAME", "Asia/Kolkata"), "--report", str(REPORT),
               "--layout", os.environ.get("LAYOUT", "square"), "--bg", os.environ.get("BG", "blur")]
        if os.environ.get("LORE", "on") == "off":
            cmd += ["--no-lore"]
        if busy and busy > now:
            cmd += ["--after", busy.isoformat()]   # continue right after the last scheduled Short
        REPORT.unlink(missing_ok=True)
        rc = gen(*cmd)

    report = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    state.setdefault("recent", [])
    state["recent"] = (state["recent"] + report.get("uploads", []))[-30:]   # what actually reached YouTube
    done_n = report.get("processed", 0)
    if done_n > 0 and (report.get("uploaded", 0) > 0 or report.get("failed", 0) == 0):
        pool["next"] += done_n                        # only jobs that were really finished; the rest wait for tomorrow
        if report.get("last_slot_utc"):
            state["busy_until"] = report["last_slot_utc"]
        if pool["next"] >= len(pool["plan"]):
            finish_pool(state, pool)
        print(f"Shorts are scheduled until {state['busy_until']}. "
              f"{max(0, len(pool['plan']) - pool['next']) if state['pool'] else 0} more are saved for the next runs.")
    else:
        print("Nothing was uploaded; this batch will be retried on the next run.")
    return rc


if __name__ == "__main__":
    sys.exit(main())
