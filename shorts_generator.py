#!/usr/bin/env python3
"""
Cutscene -> YouTube Shorts generator.

Pipeline: detect scenes -> build 20-58s candidate windows -> score for retention
(motion, loudness, loudness dynamics, cut rate) -> pick top N -> transcribe ->
Claude writes hook text / title / mood -> pick matching music -> render 9:16
with ffmpeg -> (optional) upload / schedule on YouTube.

Usage:
  python shorts_generator.py cutscenes.mp4 --game "God of War" --count 3 \
      --music-dir music --upload --spacing-hours 8
"""
import argparse, datetime as dt, json, random, re, subprocess, tempfile, textwrap, wave
from pathlib import Path

import cv2
import numpy as np
from scenedetect import ContentDetector, detect

MIN_LEN, MAX_LEN = 20, 58          # Shorts must stay under 60s
CRF, PRESET = "17", "medium"          # output quality: lower CRF = sharper (and bigger files)
MIN_SCORE = 0.25                   # skip the dullest windows (score is 0-1)
MOODS = ["epic", "sad", "tense", "calm", "action", "mystery"]
FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def esc(p):  # escape a path for ffmpeg filter args
    return str(p).replace("\\", "/").replace(":", "\\:")


# ---------- analysis ----------
def get_scenes(video):
    try:      # start_in_scene: a video with no cuts at all still counts as one scene
        scenes = detect(str(video), ContentDetector(threshold=27), start_in_scene=True)
    except TypeError:
        scenes = detect(str(video), ContentDetector(threshold=27))
    return [(s.get_seconds(), e.get_seconds()) for s, e in scenes]


def audio_rms_per_sec(video, tmp):
    wav = Path(tmp) / "a.wav"
    run(["ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(wav)])
    with wave.open(str(wav)) as w:
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)
    n = len(data) // 16000
    return np.sqrt((data[: n * 16000].reshape(n, 16000) ** 2).mean(axis=1))


def motion_per_sec(video):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    stride = max(1, int(fps / 2))
    buckets, prev, i = {}, None, 0
    while cap.grab():
        if i % stride == 0:
            ok, frame = cap.retrieve()
            if ok:
                g = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
                if prev is not None:
                    buckets.setdefault(int(i / fps), []).append(np.abs(g - prev).mean())
                prev = g
        i += 1
    cap.release()
    n = int(i / fps) + 1
    return np.array([np.mean(buckets.get(s, [0])) for s in range(n)])


def split_long(scenes, size=45):
    """Cut very long single takes into ~45s pieces so every part of them can be picked."""
    out = []
    for s, e in scenes:
        if e - s <= MAX_LEN:
            out.append((s, e))
            continue
        n = max(2, round((e - s) / size))
        step = (e - s) / n
        out += [(s + k * step, s + (k + 1) * step) for k in range(n)]
    return out


def build_windows(scenes, min_len=MIN_LEN):
    wins = []
    for i, (s, _) in enumerate(scenes):
        e, j = s, i
        while j < len(scenes) and e - s < min_len:
            e = scenes[j][1]; j += 1
        if e - s < min_len:
            break
        while j < len(scenes) and scenes[j][1] - s <= MAX_LEN:
            e = scenes[j][1]; j += 1
        wins.append((s, min(e, s + MAX_LEN)))
    return wins


def norm(x):
    x = np.array(x, dtype=float)
    return (x - x.min()) / (x.max() - x.min() + 1e-9)


def auto_count(video, minutes_per_short=4, cap=40):
    """One Short per ~4 minutes of footage (1h = 15, 2h = 30), at most `cap`."""
    c = cv2.VideoCapture(str(video))
    mins = c.get(cv2.CAP_PROP_FRAME_COUNT) / (c.get(cv2.CAP_PROP_FPS) or 30) / 60
    c.release()
    return max(1, min(cap, round(mins / minutes_per_short)))


def pick_clips(video, count, tmp):
    scenes = get_scenes(video)
    segs = split_long(scenes)
    wins = []
    for min_len in (MIN_LEN, 15, 10, 7, 5):      # short footage: accept shorter Shorts instead of none
        wins = build_windows(segs, min_len)
        if wins:
            break
    if not wins:                                 # tiny video: use all of it
        c = cv2.VideoCapture(str(video))
        total = c.get(cv2.CAP_PROP_FRAME_COUNT) / (c.get(cv2.CAP_PROP_FPS) or 30)
        c.release()
        wins = [(0.0, min(total, MAX_LEN))] if total >= 3 else []
    if not wins:
        return []
    rms, mot = audio_rms_per_sec(video, tmp), motion_per_sec(video)
    feats = []
    for s, e in wins:
        a, b = int(s), int(e)
        r, m = rms[a:b], mot[a:b]
        cuts = sum(1 for cs, _ in scenes if s <= cs < e) / (e - s)
        r3, m3 = rms[a:a + 3], mot[a:a + 3]        # the first 3 seconds decide if people swipe away
        feats.append([m.mean() if len(m) else 0, r.mean() if len(r) else 0,
                      r.std() if len(r) else 0, cuts,
                      m3.mean() if len(m3) else 0, r3.mean() if len(r3) else 0])
    f = np.array(feats)
    score = (0.28 * norm(f[:, 0]) + 0.28 * norm(f[:, 1]) + 0.10 * norm(f[:, 2]) + 0.10 * norm(f[:, 3])
             + 0.12 * norm(f[:, 4]) + 0.12 * norm(f[:, 5]))
    chosen = []
    for idx in np.argsort(-score):
        s, e = wins[idx]
        if len(wins) >= 8 and score[idx] < MIN_SCORE and chosen:
            break
        if all(e <= cs or s >= ce for cs, ce, _ in chosen):   # no overlap
            chosen.append((s, e, float(score[idx])))
        if len(chosen) == count:
            break
    return chosen


# ---------- text + metadata ----------
_WHISPER = None


def words_from_audio(wav):
    """Whisper speech-to-text with word timings (seconds from the start of the audio)."""
    global _WHISPER
    import os
    from faster_whisper import WhisperModel
    if _WHISPER is None:
        _WHISPER = WhisperModel(os.environ.get("WHISPER_MODEL", "small"), compute_type="int8")
    segs, _ = _WHISPER.transcribe(str(wav), word_timestamps=True, vad_filter=True)
    text, words = [], []
    for sg in segs:
        text.append(sg.text)
        words += [(w.start, w.end, w.word.strip()) for w in (sg.words or []) if w.word.strip()]
    return " ".join(text).strip()[:2000], words


def transcribe(video, start, end, tmp):
    """Speech to text for one clip."""
    try:
        clip = Path(tmp) / "t.wav"
        run(["ffmpeg", "-y", "-ss", str(start), "-t", str(end - start), "-i", str(video),
             "-vn", "-ac", "1", "-ar", "16000", str(clip)])
        text, words = words_from_audio(clip)
        return {"text": text, "words": words}
    except Exception as ex:
        print(f"  (speech-to-text unavailable: {ex})")
        return {"text": "", "words": []}


def make_ass(words, margin_v, path):
    """Pop-in captions: 2-3 words at a time, the spoken word highlighted, colours rotate per phrase."""
    chunks, cur = [], []
    for w in words:
        chars = sum(len(x[2]) for x in cur) + len(w[2])
        if cur and (len(cur) >= 3 or chars > 16 or w[0] - cur[-1][1] > 0.6 or cur[-1][2][-1:] in ".?!"):
            chunks.append(cur)
            cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)

    def ts(t):
        t = max(0, t)
        return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"

    palette = [r"{\c&H00FFFF&}", r"{\c&H00FF00&}", r"{\c&H0080FF&}"]   # yellow, green, orange
    white = r"{\c&HFFFFFF&}"
    lines = ["[Script Info]", "ScriptType: v4.00+", "PlayResX: 1080", "PlayResY: 1920", "WrapStyle: 0", "",
             "[V4+ Styles]",
             "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,"
             "Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,"
             "MarginL,MarginR,MarginV,Encoding",
             f"Style: Cap,DejaVu Sans,84,&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,1,0,0,0,100,100,0,0,1,9,4,2,50,50,{margin_v},1",
             "", "[Events]", "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text"]
    for ci, ch in enumerate(chunks):
        clean = [re.sub(r"[{}\\]", "", w[2]).upper() for w in ch]
        hi = palette[ci % len(palette)]
        for k, (ws, we, _) in enumerate(ch):
            end = ch[k + 1][0] if k + 1 < len(ch) else we + 0.25
            if ci + 1 < len(chunks):
                end = min(end, chunks[ci + 1][0][0])
            end = max(end, ws + 0.08)
            pop = r"{\fscx80\fscy80\t(0,100,\fscx100\fscy100)}" if k == 0 else ""   # pop-in once per phrase
            txt = pop + " ".join((hi + x + white) if j == k else x for j, x in enumerate(clean))
            lines.append(f"Dialogue: 0,{ts(ws)},{ts(end)},Cap,,0,0,0,,{txt}")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def grab_frames(video, times):
    """Return Claude image blocks for frames at the given times (seconds)."""
    import base64
    cap = cv2.VideoCapture(str(video))
    blocks = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, fr = cap.read()
        if ok:
            fr = cv2.resize(fr, (768, int(768 * fr.shape[0] / fr.shape[1])))
            b64 = base64.b64encode(cv2.imencode(".jpg", fr)[1]).decode()
            blocks.append({"type": "image", "source": {"type": "base64",
                           "media_type": "image/jpeg", "data": b64}})
    cap.release()
    return blocks


_LAST_LLM = 0.0


def llm(content):
    """Ask an AI model (images + text). Uses Gemini (free tier) if GEMINI_API_KEY is set,
    otherwise Claude if ANTHROPIC_API_KEY is set. Raises if neither is available."""
    import os
    if os.environ.get("GEMINI_API_KEY"):
        import urllib.request
        parts = []
        for c in content:
            if c["type"] == "image":
                parts.append({"inline_data": {"mime_type": c["source"]["media_type"],
                                              "data": c["source"]["data"]}})
            else:
                parts.append({"text": c["text"]})
        # newest first; falls back to the older model if the newer one is unavailable on your plan
        models = [os.environ["GEMINI_MODEL"]] if os.environ.get("GEMINI_MODEL") \
            else ["gemini-3.5-flash", "gemini-2.5-flash"]
        import time, urllib.error
        global _LAST_LLM
        time.sleep(max(0.0, 4.0 - (time.time() - _LAST_LLM)))      # stay under the free tier's per-minute limit
        last = None
        for model in models:
            for attempt in range(4):
                try:
                    req = urllib.request.Request(
                        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                        data=json.dumps({"contents": [{"parts": parts}]}).encode(),
                        headers={"Content-Type": "application/json",
                                 "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
                    with urllib.request.urlopen(req, timeout=120) as r:
                        out = json.load(r)["candidates"][0]["content"]["parts"][0]["text"]
                    _LAST_LLM = time.time()
                    return out
                except urllib.error.HTTPError as ex:
                    last = ex
                    if ex.code in (429, 500, 503) and attempt < 3:   # busy or rate-limited: wait, then retry
                        time.sleep(15 * 2 ** attempt)
                        continue
                    break
                except Exception as ex:
                    last = ex
                    break
        raise last
    import anthropic
    msg = anthropic.Anthropic().messages.create(
        model="claude-sonnet-5-5", max_tokens=500,
        messages=[{"role": "user", "content": content}])
    return msg.content[0].text


def detect_game(video, transcript=""):
    """Identify the game from frames + transcript + filename. Falls back to the filename."""
    cap = cv2.VideoCapture(str(video))
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30)
    cap.release()
    guess = re.sub(r"[_\-]+", " ", Path(video).stem).strip()
    if guess.lower() in ("", "input", "video"):
        guess = "this game"
    try:
        content = grab_frames(video, [dur * f for f in (0.1, 0.35, 0.6, 0.85)])
        content.append({"type": "text", "text":
            f"Frames from a video game cutscene. Filename: {guess}\n"
            f"Dialogue transcript (may be empty): {transcript[:800]}\n\n"
            "Identify the game. Use logos, UI, character designs, art style and dialogue. "
            'Reply ONLY with JSON: {"game": "exact title or Unknown", '
            '"confidence": "high|medium|low"}. Do not guess if unsure.'})
        d = json.loads(re.search(r"\{.*\}", llm(content), re.S).group(0))
        if d.get("game", "Unknown") != "Unknown" and d.get("confidence") != "low":
            return d["game"]
    except Exception:
        pass
    print(f"  ! Could not identify the game; using '{guess}'. Pass --game to set it.")
    return guess


def make_metadata(game, transcript, frames=None):
    fallback = {"hook": "Wait for it", "beats": [], "cta": "Would you do it?", "mood": "epic",
                "title": (f"{game} cutscene that gives me chills" if game != "this game"
                          else "This cutscene gives me chills"),
                "description": f"Best moments from {game}.", "tags": [game, "gaming", "cutscene"]}
    try:
        return json.loads(re.search(r"\{.*\}", llm((frames or []) + [{"type": "text", "text":
                f"Game: {game}\nCutscene transcript (may be empty): {transcript}\n"
                "The images are frames from this clip. Use concrete details you can see or hear "
                "(who, what, the stakes); never write generic text like 'this scene is crazy'.\n\n"
                "You write YouTube Shorts text built for maximum retention. First think of 5 different "
                "hook options, each using a different proven pattern: curiosity gap ('He had no idea what "
                "was behind that door'), a bold claim ('The most heartbreaking betrayal in gaming'), a direct "
                "question ('Would you have pulled the trigger?'), a POV ('POV: your best friend is the "
                "traitor'), or high stakes ('One choice. Everything lost.'). Pick the single strongest one. "
                "Reply with ONLY JSON: "
                '{"hook": "the winner: 3 to 7 words, plain text, no emoji, hits in the first second, '
                'creates an open loop the viewer must watch to close, never reveals the ending", '
                '"beats": [{"at": 0.35, "text": "2-4 words, re-hooks mid-video, e.g. IT GETS WORSE"}, '
                '{"at": 0.7, "text": "2-4 words, e.g. WAIT FOR THE END"}], '
                '"cta": "max 6 words shown at the very end: a comment-bait question or a teaser for part 2", '
                f'"mood": one of {MOODS} (music that fits the scene), '
                '"title": "max 60 chars, specific, curiosity-driven, no hashtags", '
                '"description": "1-2 sentences ending with a question to spark comments", '
                '"tags": ["5-8 tags"]}.'}]), re.S).group(0))
    except Exception:
        return fallback


def pick_music(music_dir, mood):
    if not music_dir:
        return None
    root = Path(music_dir)
    pool = list((root / mood).glob("*.mp3")) + list((root / mood).glob("*.wav"))
    pool = pool or [p for p in root.rglob("*") if p.suffix.lower() in (".mp3", ".wav", ".m4a")]
    return random.choice(pool) if pool else None


CATALOG = "https://incompetech.com/music/royalty-free/pieces.json"        # Kevin MacLeod's public catalog
MP3_DIR = "https://incompetech.com/music/royalty-free/mp3-royaltyfree/"  # (CC BY 4.0, credit required)
MOOD_WORDS = {
    "epic": ["epic", "heroic", "triumph", "inspir", "dramatic", "powerful", "orchestral", "adventure"],
    "sad": ["sad", "melanchol", "somber", "sorrow", "emotional", "lonely", "tragic"],
    "tense": ["tense", "suspense", "dark", "scary", "ominous", "horror", "anxious", "eerie", "menac"],
    "calm": ["calm", "peace", "relax", "serene", "gentle", "soothing", "dreamy"],
    "action": ["action", "aggress", "angry", "intense", "driving", "energetic", "fast", "chase"],
    "mystery": ["myster", "sneaky", "noir", "spy", "curious", "strange", "investigat"],
}


def fetch_music(mood, cache_dir, used):
    """Download a mood-matched track from incompetech.com (free, CC BY 4.0).
    Returns (file path, credit line) or (None, "") if anything goes wrong."""
    import urllib.parse, urllib.request
    try:
        cache = Path(cache_dir)
        cache.mkdir(exist_ok=True)

        def get(url, dest):
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                dest.write_bytes(r.read())

        cat = cache / "catalog.json"
        if not cat.exists():
            get(CATALOG, cat)
        data = json.loads(cat.read_text(encoding="utf-8"))
        rows = data if isinstance(data, list) else next((v for v in data.values() if isinstance(v, list)), [])
        words, scored = MOOD_WORDS.get(mood, MOOD_WORDS["epic"]), []
        for r in rows:
            if not isinstance(r, dict) or not r.get("filename"):
                continue
            secs = 0
            for part in str(r.get("length", "0")).split(":"):
                secs = secs * 60 + int(float(part or 0))
            if secs < 45:
                continue
            feel = str(r.get("feel", "")).lower()
            other = " ".join(str(r.get(k, "")) for k in ("genre", "description", "title")).lower()
            score = 3 * sum(w in feel for w in words) + sum(w in other for w in words)
            if score:
                scored.append((score, r))
        scored.sort(key=lambda x: -x[0])
        top = [r for _, r in scored[:15]]
        fresh = [r for r in top if r["filename"] not in used] or top
        if not fresh:
            return None, ""
        r = random.choice(fresh)
        used.add(r["filename"])
        f = cache / Path(r["filename"]).name
        if not f.exists():
            get(MP3_DIR + urllib.parse.quote(r["filename"]), f)
        return f, (f'{r.get("title", f.stem)} Kevin MacLeod (incompetech.com) '
                   "Licensed under Creative Commons: By Attribution 4.0 License "
                   "http://creativecommons.org/licenses/by/4.0/")
    except Exception as ex:
        print(f"  (could not download music: {ex})")
        return None, ""


MOOD_CHORDS = {   # note frequencies (Hz), tremolo speed, tremolo depth
    "epic":    ([73.4, 146.8, 174.6, 220.0, 293.7], 0.25, 0.5),
    "sad":     ([110.0, 130.8, 164.8, 246.9], 0.2, 0.4),
    "tense":   ([65.4, 92.5, 155.6, 233.1], 4.0, 0.6),
    "calm":    ([130.8, 164.8, 196.0, 246.9], 0.15, 0.3),
    "action":  ([82.4, 123.5, 164.8, 196.0], 2.0, 0.9),
    "mystery": ([164.8, 207.7, 261.6, 82.4], 0.3, 0.5),
}


def synth_music(mood, dur, path):
    """Free fallback when music/ has no tracks: a mood-matched synthesized pad."""
    notes, rate, depth = MOOD_CHORDS.get(mood, MOOD_CHORDS["epic"])
    cmd, labels = ["ffmpeg", "-y"], ""
    for k, f in enumerate([x for n in notes for x in (n, n * 1.004)]):   # slightly detuned pairs
        cmd += ["-f", "lavfi", "-i", f"sine=frequency={f}:duration={dur + 1}:sample_rate=44100"]
        labels += f"[{k}:a]"
    n = 2 * len(notes)
    cmd += ["-filter_complex",
            f"{labels}amix=inputs={n}:normalize=0,lowpass=f=1400,tremolo=f={rate}:d={depth},"
            f"aecho=0.8:0.7:400|700:0.4|0.3,volume=1.4,alimiter=limit=0.8[a]",
            "-map", "[a]", str(path)]
    run(cmd)
    return path


# ---------- render ----------
def plan_crop(video, s, e, layout, samples=None):
    """Find where the action is (motion + faces) and drop black letterbox bars.
    Returns (content box, region-of-interest box) as (x, y, w, h) in source pixels. When the action moves
    across the screen, the ROI x is an ffmpeg expression of t, so the 1:1 window follows it smoothly."""
    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    try:                                             # face detection is a bonus; skip it if unavailable
        face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        face = None if face.empty() else face
    except Exception:
        face = None
    BINS = 64
    dur = max(0.5, e - s)
    n = samples or int(min(30, max(8, dur / 1.5)))
    times = np.linspace(s, max(s, e - 0.6), n)
    heats, rows = [], np.zeros(H)
    for t in times:
        heat = np.zeros(BINS)
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok1, f1 = cap.read()
        cap.set(cv2.CAP_PROP_POS_MSEC, (t + 0.3) * 1000)
        ok2, f2 = cap.read()
        if ok1 and ok2:
            g1, g2 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)
            rows = np.maximum(rows, g1.mean(axis=1))
            col = cv2.absdiff(g1, g2).astype(np.float32).sum(axis=0)
            b = np.array([c.sum() for c in np.array_split(col, BINS)])
            if b.sum() > 0:
                heat += b / b.sum()                  # each sample gets one vote of motion
            if face is not None:
                small = cv2.resize(g1, (W // 2, H // 2))
                for x, _, w, _ in face.detectMultiScale(small, 1.2, 5, minSize=(30, 30)):
                    lo, hi = int(x / (W // 2) * BINS), int((x + w) / (W // 2) * BINS) + 1
                    heat[lo:hi] += 1.0 / (hi - lo)   # a face counts as one extra vote
        heats.append(heat)
    cap.release()
    ys = np.where(rows >= 12)[0]                     # rows that are not black bars
    y0, y1 = (int(ys[0]), int(ys[-1]) + 1) if len(ys) and ys[-1] - ys[0] > H * 0.4 else (0, H)
    cy, ch, cw = y0 // 2 * 2, (y1 - y0) // 2 * 2, W // 2 * 2
    content = (0, cy, cw, ch)
    if layout == "fit":
        return content, None
    if layout == "square":
        rw = rh = min(cw, ch)
    else:                                            # fill: 9:16 window
        rw = min(cw, int(ch * 9 / 16)) // 2 * 2
        rh = min(ch, int(rw * 16 / 9)) // 2 * 2
    ry = cy + (ch - rh) // 2
    L = max(1, round(rw / cw * BINS))
    idx = np.arange(BINS)
    centre = 0.02 * np.exp(-((idx - BINS / 2) / (BINS / 4)) ** 2)           # slight centre bias

    kernel = np.hanning(L + 2)[1:-1] + 0.15          # favour windows with the action in the middle

    def best(hv, near=None):                         # window start that holds the most action
        hv = hv + centre
        if near is not None:
            hv = hv + 0.03 * np.exp(-((idx - near) / L) ** 2)               # prefer staying where we are
        return int(np.argmax(np.convolve(hv, kernel, "valid")))

    def px(st):                                      # window start (bins) -> even pixel x
        return max(0, min(cw - rw, int((st + L / 2) / BINS * cw - rw / 2))) // 2 * 2

    overall = best(np.sum(heats, axis=0))
    g = max(1, round(3.0 / (dur / n)))               # one keyframe about every 3 seconds
    keys, prev = [], overall
    for i in range(0, n, g):
        hv = np.sum(heats[i:i + g], axis=0)
        st = prev if hv.sum() == 0 else best(hv, prev + L / 2)
        if abs(st - prev) < 0.15 * L:                # small drift: hold still, like a steady camera
            st = prev
        keys.append((float(np.mean(times[i:i + g])) - s, px(st)))
        prev = st
    xs = [k[1] for k in keys]
    if len(keys) < 2 or max(xs) - min(xs) < 0.05 * cw:
        return content, (px(overall), ry, rw, rh)    # the action stays put: fixed window
    expr = str(xs[-1])                               # follows the action: smooth pan between keyframes
    for k in range(len(keys) - 2, -1, -1):
        (t0, x0), (t1, x1) = keys[k], keys[k + 1]
        expr = f"if(lt(t,{t1:.2f}),{x0}+({x1}-{x0})*(t-{t0:.2f})/{max(t1 - t0, 0.1):.2f},{expr})"
    expr = f"if(lt(t,{keys[0][0]:.2f}),{xs[0]},{expr})"
    return content, (expr, ry, rw, rh)


def roi_crop(roi):
    x = f"'{roi[0]}'" if isinstance(roi[0], str) else roi[0]
    return f"crop={roi[2]}:{roi[3]}:{x}:{roi[1]}"


def build_base(layout, bg, cb, roi):
    """Filter chain that turns the source into the 1080x1920 picture, labelled [base]."""
    cx, cy, cw, ch = cb
    content = f"crop={cw}:{ch}:{cx}:{cy}"
    back = ("color=c=black:s=1080x1920:r=30[bg]" if bg == "black" else
            f"[0:v]{content},scale=1080:1920:force_original_aspect_ratio=increase,"
            "crop=1080:1920,boxblur=30:5[bg]")
    if layout == "fill":
        up = ",unsharp=5:5:0.5" if roi[3] < 1700 else ""      # enlarging a small source: sharpen a little
        return f"[0:v]{roi_crop(roi)},scale=1080:1920:flags=lanczos{up}[base]"
    small = (roi[2] if roi else cb[2]) < 1000                # source narrower than the output: enlarge + sharpen a little
    up = ",unsharp=5:5:0.5" if small else ""
    fg = (f"{roi_crop(roi)},scale=1080:1080:flags=lanczos{up}" if layout == "square"
          else f"{content},scale=1080:-2:flags=lanczos{up}")
    return f"{back};[0:v]{fg}[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2:shortest=1[base]"


def text_stage(tmp, dur, hook, game, layout, font, words, cta, beats):
    """Filter chain that runs on [base]: progress bar, hook, mid-video text, ending text, captions -> [v]."""
    hook_f, tag_f = tmp / "hook.txt", tmp / "tag.txt"
    hook_f.write_text(textwrap.fill(hook.upper(), 18))
    tag_f.write_text(game)
    style = f"fontfile='{esc(font)}':fontcolor=white:borderw=5:bordercolor=black:x=(w-text_w)/2"
    hook_y = 140 if layout == "square" else 260
    box = "box=1:boxcolor=black@0.6:boxborderw=22"
    big = f"fontfile='{esc(font)}':fontcolor=0xFFE600:borderw=4:bordercolor=black:x=(w-text_w)/2:{box}"
    texts = (f"drawtext=textfile='{esc(hook_f)}':fontsize=76:line_spacing=14:y={hook_y}:"
             f"alpha='if(lt(t,0.2),t/0.2,1)':enable='between(t,0,3.8)':{big},"
             f"drawtext=textfile='{esc(tag_f)}':fontsize=40:y=h-110:{style}")
    for n_, bt in enumerate(beats or []):                     # mid-video re-hooks
        try:
            at = max(4.0, min(dur - 4.5, float(bt["at"]) * dur))
            bf = tmp / f"beat{n_}.txt"
            bf.write_text(textwrap.fill(str(bt["text"]).upper(), 16))
            texts += (f",drawtext=textfile='{esc(bf)}':fontsize=70:line_spacing=12:y={hook_y}:"
                      f"enable='between(t,{at:.2f},{at + 2.2:.2f})':{big}")
        except Exception:
            pass
    if cta:
        cta_f = tmp / "cta.txt"
        cta_f.write_text(textwrap.fill(cta.upper(), 18))
        texts += (f",drawtext=textfile='{esc(cta_f)}':fontsize=64:line_spacing=12:y={hook_y}:"
                  f"enable='gte(t,{max(0, dur - 2.5):.2f})':{big}")
    if words:
        ass = tmp / "cap.ass"
        make_ass(words, {"square": 215, "fill": 420}.get(layout, 450), ass)
        texts += f",ass='{esc(ass)}':fontsdir='{esc(Path(font).parent)}'"
    bar = (f"color=c=0xFFE600:s=1080x14:r=30[bar];[base][bar]overlay=x='-w+w*t/{dur:.2f}':"
           "y=H-h-40:shortest=1[b2];[b2]")                   # progress bar keeps people watching
    return bar + texts + "[v]"


def render(video, start, end, hook, game, music, out, font, layout="square", bg="blur",
           words=None, cta="", beats=None):
    dur = end - start
    tmp = Path(tempfile.mkdtemp())
    cb, roi = plan_crop(video, start, end, layout)
    vf = build_base(layout, bg, cb, roi) + ";" + text_stage(tmp, dur, hook, game, layout, font, words, cta, beats)
    cmd = ["ffmpeg", "-y", "-ss", str(start), "-t", str(dur), "-i", str(video)]
    if music:
        cmd += ["-stream_loop", "-1", "-i", str(music)]
        af = ("[0:a]asplit=2[o][sc];"                       # music ducks under the cutscene audio
              f"[1:a]atrim=duration={dur},asetpts=PTS-STARTPTS,volume=0.35,"
              f"afade=t=in:d=1,afade=t=out:st={dur - 1.5}:d=1.5[m0];"
              "[m0][sc]sidechaincompress=threshold=0.04:ratio=4:attack=30:release=500[m];"
              "[o][m]amix=inputs=2:duration=first:normalize=0[a]")
        cmd += ["-filter_complex", vf + ";" + af, "-map", "[v]", "-map", "[a]"]
    else:
        cmd += ["-filter_complex", vf, "-map", "[v]", "-map", "0:a?"]
    cmd += ["-c:v", "libx264", "-preset", PRESET, "-crf", CRF, "-profile:v", "high",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-c:a", "aac", "-b:a", "256k", "-t", str(dur), str(out)]
    run(cmd)


def render_segment(video, s, e, out, layout, bg):
    """One silent 1080x1920 piece of footage, framed like a normal Short (used for lore videos)."""
    cb, roi = plan_crop(video, s, e, layout, samples=6)
    run(["ffmpeg", "-y", "-ss", str(s), "-t", str(e - s), "-i", str(video), "-filter_complex",
         build_base(layout, bg, cb, roi) + ";[base]fps=30,format=yuv420p[v]", "-map", "[v]", "-an",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", str(out)])   # near-lossless: re-encoded once more at the end


def render_lore(segments, narration, dur, words, hook, game, music, out, font, layout, bg):
    """Footage pieces + a spoken narration + captions + quiet music -> one Short."""
    tmp = Path(tempfile.mkdtemp())
    parts = []
    for k, (video, s, e) in enumerate(segments):
        p = tmp / f"seg{k}.mp4"
        render_segment(video, s, e, p, layout, bg)
        parts.append(p)
    lst, joined = tmp / "list.txt", tmp / "joined.mp4"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(joined)])
    total = dur + 0.6
    vf = "[0:v]null[base];" + text_stage(tmp, total, hook, game, layout, font, words, "", None)
    cmd = ["ffmpeg", "-y", "-i", str(joined), "-i", str(narration)]
    if music:
        cmd += ["-stream_loop", "-1", "-i", str(music)]
        af = (f"[1:a]apad,atrim=duration={total:.2f},asplit=2[n][sc];"   # music ducks under the voice
              f"[2:a]atrim=duration={total:.2f},asetpts=PTS-STARTPTS,volume=0.30,"
              f"afade=t=in:d=1,afade=t=out:st={max(0, total - 1.5):.2f}:d=1.5[m0];"
              "[m0][sc]sidechaincompress=threshold=0.02:ratio=8:attack=20:release=400[m];"
              "[n][m]amix=inputs=2:duration=first:normalize=0[a]")
    else:
        af = f"[1:a]apad,atrim=duration={total:.2f}[a]"
    cmd += ["-filter_complex", vf + ";" + af, "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", PRESET, "-crf", CRF, "-profile:v", "high",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-c:a", "aac", "-b:a", "256k", "-t", f"{total:.2f}", str(out)]
    run(cmd)


# ---------- youtube ----------
def yt_service():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    scopes = ["https://www.googleapis.com/auth/youtube.upload"]
    import os
    if os.environ.get("YT_REFRESH_TOKEN"):   # key-based login (used by GitHub Actions)
        creds = Credentials(None, refresh_token=os.environ["YT_REFRESH_TOKEN"],
                            token_uri="https://oauth2.googleapis.com/token",
                            client_id=os.environ["YT_CLIENT_ID"],
                            client_secret=os.environ["YT_CLIENT_SECRET"], scopes=scopes)
        try:
            creds.refresh(Request())
        except Exception as ex:
            raise SystemExit(
                f"YOUTUBE LOGIN FAILED: {ex}\nYour YT_REFRESH_TOKEN has probably expired (Google expires it after "
                "7 days while the OAuth consent screen is in 'Testing'), or the three YT_ secrets do not match. "
                "Publish the consent screen ('In production'), do the one-time login again and replace YT_REFRESH_TOKEN.")
        return build("youtube", "v3", credentials=creds)
    creds = None
    if Path("token.json").exists():
        creds = Credentials.from_authorized_user_file("token.json", scopes)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            creds = InstalledAppFlow.from_client_secrets_file("client_secret.json", scopes).run_local_server(port=0)
        Path("token.json").write_text(creds.to_json())
    return build("youtube", "v3", credentials=creds)


def upload(yt, path, meta, privacy, publish_at=None):
    from googleapiclient.http import MediaFileUpload
    status = {"privacyStatus": "private" if publish_at else privacy, "selfDeclaredMadeForKids": False}
    if publish_at:
        status["publishAt"] = publish_at.strftime("%Y-%m-%dT%H:%M:%SZ")
    body = {"snippet": {"title": (meta["title"] + " #Shorts")[:100],
                        "description": meta["description"] + "\n\n#Shorts #gaming",
                        "tags": meta["tags"], "categoryId": "20"},
            "status": status}
    req = yt.videos().insert(part="snippet,status", body=body,
                             media_body=MediaFileUpload(str(path), chunksize=-1, resumable=True))
    resp = None
    while resp is None:
        _, resp = req.next_chunk()
    st = resp.get("status", {})
    print(f"    YouTube accepted it: privacy={st.get('privacyStatus')}, scheduled for={st.get('publishAt') or 'NOT SCHEDULED'}")
    if publish_at and not st.get("publishAt"):
        print("    ! YouTube did not keep the schedule, so this video may stay private. This usually means your "
              "Google Cloud project has not passed YouTube's API audit. Publish it by hand in YouTube Studio.")
    return resp["id"]


def first_slot(hhmm, tz, after=None):
    """Next HH:MM in the timezone that is >= 1 hour from now and later than `after`."""
    from zoneinfo import ZoneInfo
    aliases = {"IST": "Asia/Kolkata", "EST": "America/New_York", "EDT": "America/New_York",
               "CST": "America/Chicago", "CDT": "America/Chicago", "PST": "America/Los_Angeles",
               "PDT": "America/Los_Angeles", "GMT": "UTC", "BST": "Europe/London",
               "CET": "Europe/Paris", "JST": "Asia/Tokyo", "AEST": "Australia/Sydney"}
    tz = aliases.get(tz.strip().upper(), tz.strip())
    h, m = map(int, hhmm.split(":"))
    now = dt.datetime.now(ZoneInfo(tz))
    slot = now.replace(hour=h, minute=m, second=0, microsecond=0)
    floor = now + dt.timedelta(hours=1)
    if after:
        floor = max(floor, after)
    while slot <= floor:
        slot += dt.timedelta(days=1)
    return slot


def upload_with_retry(yt, path, meta, privacy, publish_at, tries=3):
    """Try up to `tries` times. Returns the video id, or None if every attempt failed."""
    import time
    from googleapiclient.errors import HttpError
    for attempt in range(1, tries + 1):
        try:
            return upload(yt, path, meta, privacy, publish_at)
        except HttpError as ex:
            if ex.resp.status == 403 and b"quota" in ex.content.lower():
                raise SystemExit("YouTube daily quota reached. Run again tomorrow.")
            err = ex
        except Exception as ex:
            err = ex
        print(f"    upload attempt {attempt}/{tries} failed: {err}")
        if attempt < tries:
            time.sleep(30 * attempt)
    print(f"    giving up on {path} after {tries} attempts")
    return None


# ---------- main ----------
# ---------- "Did you know?" lore videos ----------
def media_duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                        str(path)], capture_output=True, text=True)
    return float(r.stdout.strip())


def make_lore_script(game, frames):
    """AI writes a narrated 'Did you know?' script. Returns None unless it is sure of its facts."""
    try:
        d = json.loads(re.search(r"\{.*\}", llm((frames or []) + [{"type": "text", "text":
            f"Game: {game}. The images are frames from a cutscene of this game.\n\n"
            "Write the narration for a YouTube Short called 'Did you know?' about this game's lore, "
            "a hidden detail or an easter egg. ACCURACY COMES FIRST: use only facts you are certain are "
            "true and widely documented (official lore, developer interviews, well-known easter eggs). "
            f"If you are not sure this is really {game}, or you are not certain of enough facts, set "
            '"script" to an empty string. Avoid spoiling major story twists. Rules for the script: '
            "55 to 85 words (about 25 to 35 seconds spoken). The first sentence is a punchy hook that "
            "starts with 'Did you know' or a bold question. Then 2 or 3 facts, one sentence each, each "
            "more surprising than the last. The last sentence is a question that invites comments. "
            "Plain spoken English: no emoji, no hashtags, no stage directions, no lists. Reply with ONLY JSON: "
            '{"hook": "max 6 words, shown as on-screen title", "script": "the narration", '
            f'"mood": one of {MOODS}, "title": "max 60 chars, curiosity-driven, no hashtags", '
            '"description": "1-2 sentences", "tags": ["5-8 tags"]}'}]), re.S).group(0))
        return d if len(str(d.get("script", "")).split()) >= 25 else None
    except Exception as ex:
        print(f"  (could not write a lore script: {ex})")
        return None


def tts(text, out_wav, tmp):
    """Text to speech: edge-tts (free, natural voices), then espeak-ng (robotic, offline) as a backup."""
    import os
    voice = os.environ.get("TTS_VOICE", "en-US-GuyNeural")
    try:
        import asyncio
        import edge_tts
        mp3 = Path(tmp) / "narration.mp3"
        asyncio.run(edge_tts.Communicate(text, voice, rate="+6%").save(str(mp3)))
        run(["ffmpeg", "-y", "-i", str(mp3), "-ar", "44100", "-ac", "2", str(out_wav)])
        return True
    except Exception as ex:
        print(f"  (edge-tts failed: {ex}; trying espeak-ng)")
    try:
        run(["espeak-ng", "-v", "en-us+m3", "-s", "160", "-w", str(out_wav), text])
        return True
    except Exception as ex:
        print(f"  (no text-to-speech available: {ex})")
        return False


def even_words(text, dur):
    """Backup caption timing: spread the words over the narration by length."""
    ws = text.split()
    total = sum(len(w) + 1 for w in ws)
    t, out = 0.0, []
    for w in ws:
        d = dur * (len(w) + 1) / total
        out.append((t, t + d, w))
        t += d
    return out


def choose_music(a, mood, dur, tmp, tag, used):
    """Your own tracks -> free download (credited) -> synthesized pad."""
    music, credit = pick_music(a.music_dir, mood), ""
    if not music and not a.no_music_download:
        music, credit = fetch_music(mood, "music_cache", used)
    if not music:
        music = synth_music(mood, dur, Path(tmp) / f"music_{tag}.wav")
    return music, credit


def hashtags(game):
    tag = "" if game.lower() == "this game" else re.sub(r"\W", "", game)
    return (f"#{tag} " if tag else "") + "#gaming #cutscene"


def build_lore_short(job, a, tmp, used):
    """The separate narrated 'Did you know?' Short. Returns (file, metadata) or None."""
    game, src = job.get("game"), job.get("sources") or []
    if not game or not src:
        return None
    tag = job.get("tag") or "lore"
    first = src[0]
    sc = make_lore_script(game, grab_frames(first["video"], [first["s"] + (first["e"] - first["s"]) * f
                                                              for f in (0.2, 0.5, 0.8)]))
    if not sc:
        print("  Lore video skipped: not enough confident facts about this game.")
        return None
    narr = Path(tmp) / f"narr_{tag}.wav"
    if not tts(sc["script"], narr, tmp):
        return None
    dur = media_duration(narr)
    if dur > 57:
        print(f"  Lore video skipped: narration is {dur:.0f}s, too long for a Short.")
        return None
    try:
        words = words_from_audio(narr)[1] or even_words(sc["script"], dur)
    except Exception:
        words = even_words(sc["script"], dur)
    segments, covered, off, need = [], 0.0, 0.0, dur + 1.5
    for _ in range(60):                                      # ~6s pieces of footage, best clips first
        added = False
        for c in src:
            s_ = c["s"] + off
            if s_ + 3 <= c["e"]:
                e_ = min(c["e"], s_ + 6)
                segments.append((c["video"], s_, e_))
                covered += e_ - s_
                added = True
                if covered >= need:
                    break
        if covered >= need:
            break
        if not added and not segments:
            return None
        off = off + 6 if added else 0.0                      # out of fresh footage: reuse from the start
    mood = sc.get("mood", "calm")
    music, credit = choose_music(a, mood, dur + 2, tmp, tag, used)
    out = Path(a.out) / f"{tag}.mp4"
    render_lore(segments, narr, dur, words, sc.get("hook") or "Did you know?", game, music, out,
                a.font, a.layout, a.bg)
    desc = sc.get("description", "") + "\n\n" + hashtags(game) + " #lore #didyouknow"
    if credit:
        desc += "\n\nMusic: " + credit
    if job.get("credit"):
        desc += "\n\n" + job["credit"]
    print(f"[lore] {out} ({dur:.0f}s narration) '{sc.get('hook')}'")
    return out, {"title": sc.get("title") or f"{game} lore you didn't know", "description": desc,
                 "tags": sc.get("tags") or [game, "lore", "gaming"]}


def build_clip_short(job, a, tmp, games, used):
    """A normal cutscene Short with captions, hook text and music. Returns (file, metadata)."""
    video, n, s_, e_ = job["video"], job["n"], job["s"], job["e"]
    tr = transcribe(video, s_, e_, tmp)
    game = job.get("game") or games.get(video)
    if not game:
        game = games[video] = detect_game(video, tr["text"])
        print(f"Game: {game}")
    frames = grab_frames(video, [s_ + (e_ - s_) * f for f in (0.2, 0.5, 0.8)])
    meta = make_metadata(game, tr["text"], frames)
    meta["description"] += "\n\n" + hashtags(game)
    if job.get("credit"):
        meta["description"] += "\n\n" + job["credit"]
    music, credit = choose_music(a, meta.get("mood", "epic"), e_ - s_ + 1, tmp, n, used)
    if credit:
        meta["description"] += "\n\nMusic: " + credit
    out = Path(a.out) / f"{job.get('tag') or Path(video).stem}_short{n}.mp4"
    render(video, s_, e_, meta["hook"], game, music, out, a.font, a.layout, a.bg,
           tr["words"], meta.get("cta", ""), meta.get("beats"))
    print(f"[{n}] {out} ({s_:.0f}-{e_:.0f}s, rating {job.get('score', 0) * 10:.1f}/10) '{meta['hook']}'")
    return out, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="*")
    ap.add_argument("--game", help="leave out to auto-detect from the video")
    ap.add_argument("--count", default="auto", help='Shorts per video: a number, or "auto" (about 1 per 4 min)')
    ap.add_argument("--per-run", type=int, default=6, help="max uploads per run (YouTube quota)")
    ap.add_argument("--skip", type=int, default=0, help="clips already done in earlier runs")
    ap.add_argument("--music-dir", help="folder with mood subfolders: epic/ sad/ tense/ ...")
    ap.add_argument("--out", default="shorts_out")
    ap.add_argument("--font", default=next((f for f in FONTS if Path(f).exists()), FONTS[0]))
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--privacy", default="private", choices=["private", "unlisted", "public"])
    ap.add_argument("--daily-at", default="15:00", help="publish time HH:MM (24h), one short per day")
    ap.add_argument("--timezone", default="Asia/Kolkata", help="e.g. America/New_York, Europe/London, Asia/Kolkata")
    ap.add_argument("--layout", default="square", choices=["square", "fill", "fit"],
                    help="square: 1:1 window on the action; fill: 9:16 window; fit: whole frame")
    ap.add_argument("--bg", default="blur", choices=["blur", "black"], help="background around the video")
    ap.add_argument("--no-music-download", action="store_true",
                    help="never download tracks (use only music/ and the built-in synthesized pads)")
    ap.add_argument("--min-rating", type=float, default=2.5,
                    help="0-10: skip clips rated below this, but only when a video has 8+ candidates "
                         "(the best clip is always kept). 0 = never skip")
    ap.add_argument("--no-lore", action="store_true", help="do not make the narrated 'Did you know?' lore Shorts")
    ap.add_argument("--crf", default="17", help="video quality, 14 (best/biggest) to 23 (smaller); default 17")
    ap.add_argument("--preset", default="medium", help="x264 speed/quality: fast, medium or slow")
    ap.add_argument("--credit", help="credit line appended to every description")
    ap.add_argument("--after", help="ISO time; schedule only after this (used by the queue runner)")
    ap.add_argument("--report", help="write a JSON summary here when finished")
    ap.add_argument("--analyze-json", help="analyse the videos, write their ranked clips here, then stop")
    ap.add_argument("--jobs", help="JSON list of clips to render and upload (used by the queue runner)")
    a = ap.parse_args()
    global MIN_SCORE, CRF, PRESET
    MIN_SCORE = a.min_rating / 10
    CRF, PRESET = str(a.crf), a.preset

    if a.analyze_json:                      # analysis only: rank the best clips of each video
        out = {}
        for video in a.videos:
            with tempfile.TemporaryDirectory() as tmp:
                total = auto_count(video) if a.count == "auto" else int(a.count)
                clips = pick_clips(video, total, tmp)
            game = a.game or (detect_game(video, "") if clips else "")
            out[video] = {"game": game, "clips": [[n, s_, e_, sc] for n, (s_, e_, sc) in enumerate(clips, 1)]}
        Path(a.analyze_json).write_text(json.dumps(out))
        return

    Path(a.out).mkdir(exist_ok=True)
    yt = yt_service() if a.upload else None
    after = dt.datetime.fromisoformat(a.after) if a.after else None
    slot = first_slot(a.daily_at, a.timezone, after)
    failed = 0
    stats = {"uploaded": 0, "failed": 0, "processed": 0, "last_slot_utc": None, "uploads": []}
    if a.report:
        import atexit   # runs even when we exit early (e.g. quota reached)
        atexit.register(lambda: Path(a.report).write_text(json.dumps(stats)))

    if a.jobs:                              # clips chosen by the queue runner
        batch = json.loads(Path(a.jobs).read_text())
        stats["total"] = stats["end"] = len(batch)
    else:                                   # standalone: analyse, then take this run's slice
        plan = []
        for video in a.videos:
            with tempfile.TemporaryDirectory() as tmp:
                total = auto_count(video) if a.count == "auto" else int(a.count)
                vclips = [{"video": video, "n": n, "s": s_, "e": e_, "score": sc,
                           "game": a.game, "credit": a.credit}
                          for n, (s_, e_, sc) in enumerate(pick_clips(video, total, tmp), 1)]
            if vclips and not a.no_lore:        # one narrated "Did you know?" Short per video
                vclips.insert(min(2, len(vclips)), {
                    "lore": True, "game": a.game, "credit": a.credit, "tag": f"{Path(video).stem}_lore",
                    "sources": [{"video": c["video"], "s": c["s"], "e": c["e"]} for c in vclips[:6]]})
            plan += vclips
        batch = plan[a.skip:a.skip + a.per_run]
        stats["total"], stats["end"] = len(plan), a.skip + len(batch)
        print(f"{len(plan)} good clips found; making {len(batch)} now (clips {a.skip + 1}-{stats['end']}).")

    games, used_tracks = {}, set()
    with tempfile.TemporaryDirectory() as tmp:
        for job in batch:
            if job.get("skip"):               # nothing to make for this slot (e.g. a missing file)
                stats["processed"] += 1
                continue
            if job.get("lore"):
                if a.no_lore:
                    stats["processed"] += 1
                    continue
                res = build_lore_short(job, a, tmp, used_tracks)
            else:
                res = build_clip_short(job, a, tmp, games, used_tracks)
            if not res:                       # skipped (e.g. no confident lore facts)
                stats["processed"] += 1
                continue
            out, meta = res
            if yt:
                vid = upload_with_retry(yt, out, meta, a.privacy, slot.astimezone(dt.timezone.utc))
                if vid:
                    print(f"    uploaded, goes live {slot:%Y-%m-%d %H:%M %Z}: https://youtube.com/shorts/{vid}")
                    stats["uploaded"] += 1
                    stats["uploads"].append({"id": vid, "title": meta["title"],
                                             "live": slot.astimezone(dt.timezone.utc).isoformat()})
                    stats["last_slot_utc"] = slot.astimezone(dt.timezone.utc).isoformat()
                    slot += dt.timedelta(days=1)   # next short = next day, same time
                else:
                    failed += 1
                    stats["failed"] += 1
            stats["processed"] += 1           # finished with this job (a quota stop leaves the rest for tomorrow)
    if failed:
        raise SystemExit(f"{failed} upload(s) failed after 3 attempts each")


if __name__ == "__main__":
    main()
