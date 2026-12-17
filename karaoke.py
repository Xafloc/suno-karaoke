"""Turn a Suno song into a sing-along karaoke video (cover art + word-timed lyrics).

Usage:
    uv run karaoke.py ~/Downloads/"Song Title.m4a"            # a Suno download (has lyrics + song id built in)
    uv run karaoke.py https://suno.com/s/XXXX                 # finds the audio in ~/Downloads by title
    uv run karaoke.py https://suno.com/s/XXXX --audio song.mp3 --image cover.png
    uv run karaoke.py https://suno.com/s/XXXX --preview 60    # quick 60s test render
    uv run karaoke.py https://suno.com/s/XXXX --realign       # redo timing (ignore saved timings.json)
    uv run karaoke.py song.m4a --title "Short Title"          # override Suno's title
    uv run karaoke.py song.m4a --compare --preview 60          # suno vs mms vs best timing, side by side
    uv run karaoke.py song.m4a --timing best --realign         # redo timing even if timings.json exists
    uv run karaoke.py song.m4a --lead 0.2 --color "#ff5fa2"    # highlight further ahead / another colour

Pipeline: Suno metadata (title, lyrics, cover) -> Demucs vocal isolation (htdemucs_ft, GPU) ->
word timings -> frames drawn with Pillow -> ffmpeg MP4, muxed twice: with vocals, and on the
Demucs instrumental from the same file (so the karaoke version can't drift).

Word timings come from two sources, picked per line ("best", the default when Suno's are available):
  suno - the word timings Suno's own player uses. Fetching them needs SUNO_TOKEN (the __session
         cookie while logged in to suno.com); they're cached in output/<title>/suno_aligned.json.
         Usually right, but can collapse a whole section to a single instant.
  mms  - torchaudio's MMS forced aligner (wav2vec2, as WhisperX uses) on the isolated vocals.
         Precise, but can lose its place after a lyric that isn't actually sung.
Lines neither source can place over singing are dropped (Suno lyrics sometimes include lines the
vocal never sings). Timings are saved to output/<title>/timings.json; edit it and re-run to fix lines.
"""

import argparse
import json
import re
import subprocess
import sys
import unicodedata
from io import BytesIO
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageColor, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).parent
OUTPUT = ROOT / "output"
CLIP_API = "https://studio-api.prod.suno.com/api/clip/{}"
UA = {"User-Agent": "Mozilla/5.0"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".aac", ".ogg"}

W, H, FPS = 1920, 1080, 30
FONT = "/System/Library/Fonts/Avenir Next.ttc"
BOLD, DEMI, MEDIUM = 0, 2, 5  # face indexes in the .ttc
LEAD_IN = 3.0                  # seconds the countdown shows before singing resumes after a long break
LONG_GAP = 4.0                 # gaps at least this long clear the screen and get a countdown


# ---------- Suno ----------

def fetch_song(url: str) -> dict:
    """Resolve a suno.com link (short /s/ or /song/) to its clip metadata."""
    m = re.search(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", url)
    if not m:
        r = requests.get(url, headers=UA, allow_redirects=True, timeout=30)
        m = re.search(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", r.url)
        if not m:
            sys.exit(f"Couldn't find a song id in {url}")
    r = requests.get(CLIP_API.format(m.group(0)), headers=UA, timeout=30)
    r.raise_for_status()
    return r.json()


def file_tags(path: Path) -> dict:
    """Container tags of an audio file (Suno downloads carry 'lyrics' and 'comment' with the song id)."""
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags", "-of", "json", str(path)],
                         capture_output=True, text=True).stdout
    return {k.lower(): v for k, v in json.loads(out or "{}").get("format", {}).get("tags", {}).items()}


def song_from_file(path: Path) -> dict:
    """Clip metadata for a downloaded Suno file, via the song id Suno writes into its comment tag."""
    tags = file_tags(path)
    m = re.search(r"id=([0-9a-f-]{36})", tags.get("comment", ""))
    clip = fetch_song(m.group(1)) if m else {}
    clip.setdefault("title", path.stem)
    clip.setdefault("metadata", {})
    if not clip["metadata"].get("prompt"):
        clip["metadata"]["prompt"] = tags.get("lyrics", "")
    return clip


def parse_lyrics(text: str) -> list[str]:
    """Lyric lines to sing, without [Section: notes] tags or blank lines."""
    lines = []
    for raw in text.splitlines():
        line = re.sub(r"\[[^\]]*\]", "", raw).strip()
        if line:
            lines.append(line)
    return lines


def is_audio(path: Path) -> bool:
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                            "stream=codec_name", "-of", "csv=p=0", str(path)],
                           capture_output=True, text=True)
    return probe.returncode == 0 and probe.stdout.strip() != ""


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).replace("’", "'")
    return re.sub(r"[^a-z0-9]", "", s.lower())


def find_audio(clip: dict, workdir: Path, given: str | None) -> Path:
    """Use --audio, else a public Suno download, else a file in ~/Downloads named like the song."""
    if given:
        p = Path(given).expanduser()
        if not is_audio(p):
            sys.exit(f"Not a readable audio file: {p}")
        return p
    dest = workdir / "song.mp3"
    for url in [f"https://cdn1.suno.ai/{clip['id']}.mp3", clip.get("audio_url", "")]:
        if not url.startswith("http"):
            continue
        r = requests.get(url, headers=UA, timeout=60)
        if r.ok and len(r.content) > 100_000:
            dest.write_bytes(r.content)
            if is_audio(dest):
                return dest
    title = norm(clip["title"])
    candidates = sorted((p for p in (Path.home() / "Downloads").iterdir()
                         if p.suffix.lower() in AUDIO_EXTS and title and title in norm(p.stem)),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    for p in candidates:
        if is_audio(p):
            print(f"Using audio from Downloads: {p.name}", file=sys.stderr)
            return p
    sys.exit(f"Suno doesn't allow downloading this song's audio directly (it's private).\n"
             f"Download it from the song page (⋯ > Download > MP3 or WAV) into ~/Downloads, "
             f"then re-run, or pass --audio PATH.")


def find_backing(audio: Path, title: str) -> str | None:
    """A Suno 'No Vocals' download of the same song, next to it or in ~/Downloads."""
    for folder in (audio.parent, Path.home() / "Downloads"):
        for p in sorted(folder.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True):
            name = norm(p.stem)
            if (p.suffix.lower() in AUDIO_EXTS and "novocals" in name and norm(title) in name
                    and p != audio and is_audio(p)):
                print(f"Karaoke backing track: {p.name}", file=sys.stderr)
                return str(p)
    return None


def fetch_cover(clip: dict) -> Image.Image:
    url = clip.get("image_large_url") or clip["image_url"]
    return Image.open(BytesIO(requests.get(url, headers=UA, timeout=30).content)).convert("RGB")


# ---------- timing ----------

def isolate_vocals(audio: Path, workdir: Path) -> Path:
    out = workdir / "htdemucs_ft" / audio.stem / "vocals.wav"
    if out.exists() and out.stat().st_mtime >= audio.stat().st_mtime:
        return out  # (a newer download with the same name gets re-separated)
    print("Separating vocals (Demucs)...", file=sys.stderr)
    subprocess.run([sys.executable, "-m", "demucs", "--two-stems", "vocals", "-n", "htdemucs_ft",
                    "-o", str(workdir), str(audio)], check=True)
    return out


_models = {}


def device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def whisper(model_name: str):
    import stable_whisper
    if model_name not in _models:
        _models[model_name] = stable_whisper.load_model(model_name, device=device())
    return _models[model_name]


# ----- timing source 1: Suno's own word timings -----

def suno_aligned(clip_id: str, workdir: Path) -> list[list[dict]]:
    """Word timings Suno computed for its own player (what its site highlights as it plays), split
    into the lines as sung. Cached in suno_aligned.json; fetching needs SUNO_TOKEN (the value of the
    __session cookie on suno.com while logged in). [] if unavailable."""
    cache = workdir / "suno_aligned.json"
    if not cache.exists():
        token = __import__("os").environ.get("SUNO_TOKEN")
        if not token:
            return []
        r = requests.get(f"https://studio-api.prod.suno.com/api/gen/{clip_id}/aligned_lyrics/v2/",
                         headers={**UA, "Authorization": f"Bearer {token}"}, timeout=30)
        if not r.ok:
            print(f"Suno word timings unavailable ({r.status_code}); is SUNO_TOKEN current?", file=sys.stderr)
            return []
        cache.write_text(json.dumps({"aligned_words": r.json()["aligned_words"]}))
    lines, cur, in_tag, carry = [], [], False, ""
    for a in json.loads(cache.read_text())["aligned_words"]:
        text = a["word"]
        if "[" in text:
            in_tag = True
        if in_tag:
            if "]" not in text:
                continue
            in_tag, text = False, text[text.rindex("]") + 1:]
        if text.lstrip(" ").startswith("\n") and cur:
            lines.append(cur); cur = []
        word, opens = text.strip(), ""
        if word.endswith("("):  # Suno glues an ad-lib's "(" onto the word before it
            word, opens = word[:-1].strip(), "("
        word, carry = carry + word if word else "", opens if word else carry + opens
        if word:
            cur.append({"word": word, "start": round(a["start_s"], 3), "end": round(a["end_s"], 3),
                        "prob": round(a.get("p_align", 1.0) if a.get("success", True) else 0.0, 3)})
        if text.rstrip(" ").endswith("\n") and cur:
            lines.append(cur); cur = []
    if cur:
        lines.append(cur)
    return lines


# ----- timing source 2: wav2vec2 forced alignment (as WhisperX does) on the isolated vocals -----

def load_mono(path: Path, sr: int = 16000) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", str(sr),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def mms_align(vocals: Path, lines: list[str]) -> list[list[dict]]:
    """Word timings from torchaudio's MMS forced aligner: a wav2vec2 model that labels every
    20 ms of audio with the letter being voiced, then finds the best path through the known
    lyrics. Unlike Whisper's timestamps, its word boundaries come from the sound itself."""
    import torch
    import torchaudio
    bundle = torchaudio.pipelines.MMS_FA
    dev = device()
    print(f"Aligning lyrics (MMS forced aligner on {dev})...", file=sys.stderr)
    model = bundle.get_model(with_star=True).to(dev).eval()
    vocab = bundle.get_dict(star="*")
    audio = load_mono(vocals)
    hop, win, ctx = 320, 16000 * 30, 16000 * 2
    chunks = []
    with torch.inference_mode():
        for c in range(0, len(audio), win):
            a, b = max(0, c - ctx), min(len(audio), c + win + ctx)
            em, _ = model(torch.from_numpy(audio[a:b])[None].to(dev))
            k0 = (c - a) // hop
            chunks.append(em[0, k0: k0 + (min(win, len(audio) - c)) // hop].cpu())
    emission = torch.cat(chunks)
    # Each line starts with a "*" so stray sounds (breaths, ad-libs, bleed) don't steal letters.
    tokens, index = [], []  # index: (line, word) for each real word, in token order
    for li, line in enumerate(lines):
        tokens.append([vocab["*"]])
        index.append(None)
        for wi, word in enumerate(line.split()):
            chars = [vocab[ch] for ch in unicodedata.normalize("NFKD", word.lower()).replace("’", "'")
                     if ch in vocab and ch != "*"]
            if chars:
                tokens.append(chars)
                index.append((li, wi))
    flat = torch.tensor([t for word in tokens for t in word], dtype=torch.int32)
    labels, scores = torchaudio.functional.forced_align(emission[None], flat[None], blank=0)
    spans = torchaudio.functional.merge_tokens(labels[0], scores[0].exp())
    sec = hop / 16000
    timed = [[] for _ in lines]
    pos = 0
    for word_tokens, where in zip(tokens, index):
        ws = spans[pos: pos + len(word_tokens)]
        pos += len(word_tokens)
        if where is None:
            continue
        li, wi = where
        timed[li].append({"word": lines[li].split()[wi], "start": round(ws[0].start * sec, 3),
                          "end": round(ws[-1].end * sec, 3),
                          "prob": round(float(np.mean([s.score for s in ws])), 3)})
    return attach_punctuation(lines, timed)


def voice_activity(vocals: Path) -> tuple[np.ndarray, float]:
    """Per-20ms 'is she singing' flags for the isolated vocal track."""
    audio = load_mono(vocals)
    hop = 320
    frames = audio[: len(audio) // hop * hop].reshape(-1, hop)
    level = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    return level > np.percentile(level, 95) - 30, hop / 16000


def trim_held_ends(vocals: Path, timed: list[list[dict]]) -> list[list[dict]]:
    """A line's last word often 'ends' only when the next line starts, so its highlight would crawl
    through the instrumental after it. End long words where the voice actually stops."""
    active, sec = voice_activity(vocals)
    for words in timed:
        for k, w in enumerate(words):
            if w["end"] - w["start"] < 1.0:
                continue
            a, b = int((w["start"] + 0.3) / sec), min(int(w["end"] / sec), len(active))
            quiet = 0
            for f in range(a, b):
                quiet = 0 if active[f] else quiet + 1
                if quiet >= 15:  # 0.3 s of silence: the note is over
                    w["end"] = round(max(w["start"] + 0.3, (f - 14) * sec), 3)
                    break
    return timed


def line_score(words: list[dict], active: np.ndarray, sec: float) -> float:
    """How believable a line's timing is: the share of each word's time that has voice in it,
    minus a penalty for words squashed to nothing (the usual sign an aligner lost its place)."""
    if not words:
        return -1.0
    voiced = []
    for w in words:
        a, b = int(w["start"] / sec), max(int(w["start"] / sec) + 1, int(w["end"] / sec))
        voiced.append(active[a:b].mean() if a < len(active) else 0.0)
    squashed = sum(w["end"] - w["start"] < 0.05 for w in words) / len(words)
    return float(np.mean(voiced)) - squashed


def onset_strength(vocals: Path):
    """f(t): the biggest jump in vocal loudness (dB) within 0.25 s of t; a word truly starts at a jump."""
    a = load_mono(vocals)
    f = a[: len(a) // 160 * 160].reshape(-1, 160)
    db = 20 * np.log10(np.sqrt((f ** 2).mean(axis=1)) + 1e-9)  # 10 ms frames

    def strength(t: float) -> float:
        best = -99.0
        for c in range(max(15, int((t - 0.25) * 100)), min(len(db) - 15, int((t + 0.25) * 100))):
            best = max(best, db[c: c + 15].mean() - db[c - 15: c].mean())
        return best
    return strength


def pick_best(vocals: Path, a: list[list[dict]], b: list[list[dict]], names=("suno", "mms")) -> list[list[dict]]:
    """Per line, keep `a` unless it is clearly less believable than `b`. A line neither can place
    over singing without running into the line before is dropped: Suno's written lyrics sometimes
    include lines the generated vocal never sings, and showing those is worse than skipping them."""
    active, sec = voice_activity(vocals)
    strength = onset_strength(vocals)
    out, switched, dropped, fixed = [], [], [], []
    prev_end = 0.0
    for i, (la, lb) in enumerate(zip(a, b)):
        options = []
        for k, line in ((0, la), (1, lb)):
            if not line:
                continue
            score = line_score(line, active, sec) + (0.15 if k == 0 else 0.0)  # tie goes to `a`
            if line[0]["start"] < prev_end - 1.0:  # would sit on top of the previous line
                score -= 1.0
            options.append((score, k, line))
        if not options or max(o[0] for o in options) < 0.5:
            dropped.append(i + 1)
            out.append([])
            continue
        score, k, line = max(options, key=lambda o: o[0])
        if k == 1:
            switched.append(i + 1)
        elif len(la) == len(lb):
            # The line agrees overall, so `b` hasn't lost its place. Where a single word is more
            # than half a second off, take b's time if the voice clearly starts there instead.
            d = [abs(x["start"] - y["start"]) for x, y in zip(la, lb)]
            if np.median(d) < 0.25:
                take = [dd > 0.5 and strength(y["start"]) > strength(x["start"]) + 1.0
                        for x, y, dd in zip(la, lb, d)]
                line = [dict(y) if t else x for x, y, t in zip(la, lb, take)]
                fixed += [f"{i + 1}:{y['word']}" for y, t in zip(lb, take) if t]
                for w, nxt in zip(line, line[1:]):  # keep words from overlapping their neighbours
                    w["end"] = min(w["end"], nxt["start"])
                    w["start"] = min(w["start"], w["end"] - 0.05)
        out.append(line)
        prev_end = line[-1]["end"]
    print(f"Best of both: {names[1]} timing used for lines {switched or 'none'}, {names[0]} for the rest",
          file=sys.stderr)
    if fixed:
        print(f"  single words re-timed from {names[1]}: {', '.join(fixed)}", file=sys.stderr)
    if dropped:
        print(f"Dropped lines {dropped}: neither timing finds them sung (check by ear; "
              f"put them back in timings.json if they are)", file=sys.stderr)
    return out


def compare_timings(a: list[list[dict]], b: list[list[dict]], names=("A", "B")) -> list[float]:
    """Print how far two sets of word timings disagree; returns per-word start differences."""
    diffs, bad = [], []
    for i, (la, lb) in enumerate(zip(a, b)):
        d = [wb["start"] - wa["start"] for wa, wb in zip(la, lb)]
        diffs += d
        if d and np.median(np.abs(d)) > 0.25:
            bad.append((i + 1, " ".join(w["word"] for w in la), float(np.median(d))))
    ad = np.abs(diffs)
    print(f"{names[0]} vs {names[1]}: median word-start difference {np.median(ad) * 1000:.0f} ms, "
          f"{(ad < 0.1).mean():.0%} within 100 ms, {(ad < 0.25).mean():.0%} within 250 ms", file=sys.stderr)
    for n, text, m in bad:
        print(f"  line {n} ({names[1]} {m * 1000:+.0f} ms): {text}", file=sys.stderr)
    return diffs


def align(vocals, lines: list[str], model_name: str, offset: float = 0.0) -> list[list[dict]]:
    """Word timings per line, from forcing Whisper to follow the known lyrics.
    `vocals` is a file, or a 16 kHz mono array clipped from one starting at `offset` seconds."""
    if isinstance(vocals, Path):
        print(f"Aligning lyrics (Whisper {model_name})...", file=sys.stderr)
        vocals = str(vocals)
    result = whisper(model_name).align(vocals, "\n".join(lines), language="en", verbose=None)
    aligned = [(norm(w.word), w.start + offset, w.end + offset, w.probability) for w in result.all_words()]

    # Map aligned words back onto our lyric words by walking both character streams,
    # so it doesn't matter if Whisper split or merged words differently.
    chars = []  # (start, end, prob) for every normalized character of aligned output
    for text, s, e, p in aligned:
        chars += [(s, e, p)] * len(text)
    timed, pos = [], 0
    for line in lines:
        words = []
        for word in line.split():
            n = len(norm(word))
            if n == 0 or pos + n > len(chars):
                continue
            first, last = chars[pos], chars[pos + n - 1]
            words.append({"word": word, "start": round(first[0], 3), "end": round(last[1], 3),
                          "prob": round(min(first[2], last[2]), 3)})
            pos += n
        timed.append(words)
    if pos != len(chars):
        print(f"Warning: lyric/alignment mismatch ({pos} vs {len(chars)} chars)", file=sys.stderr)
    return timed


def realign_broken_lines(vocals: Path, lines: list[str], timed: list[list[dict]], starts: list[float],
                         model_name: str) -> list[list[dict]]:
    """Whisper sometimes loses its place in a quiet or sparse section and crams several lines
    into a moment. Suno's subtitles say roughly when each line starts, so re-align any line that
    contradicts them on its own, using only the audio between its start and the next line's."""
    if len(starts) != len(lines):
        return timed
    sr = 16000
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(vocals), "-ac", "1", "-ar", str(sr),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    audio = np.frombuffer(raw, np.float32)
    total = len(audio) / sr
    fixed = []
    for i, (line, words) in enumerate(zip(lines, timed)):
        nxt = starts[i + 1] if i + 1 < len(starts) else min(starts[i] + 12, total)
        squashed = sum(w["end"] - w["start"] < 0.04 for w in words)
        broken = (not words or squashed >= max(2, len(words) / 3)
                  or abs(words[0]["start"] - starts[i]) > 1.5 or words[-1]["end"] > nxt + 1.5)
        if not broken or nxt - starts[i] < 0.5:
            continue
        a, b = max(0.0, starts[i] - 0.5), min(total, nxt + 0.3)
        redo = align(audio[int(a * sr): int(b * sr)].copy(), [line], model_name, offset=a)[0]
        if redo and len(redo) == sum(1 for t in line.split() if norm(t)):
            timed[i] = redo
            fixed.append(i + 1)
    if fixed:
        print(f"Re-aligned lines {fixed} within Suno's line timings", file=sys.stderr)
    return timed


def attach_punctuation(lines: list[str], timed: list[list[dict]]) -> list[list[dict]]:
    """Words that are pure punctuation (e.g. '-') get skipped by align; fold them into neighbours."""
    for line, words in zip(lines, timed):
        if len(words) != len(line.split()):
            tokens = line.split()
            fixed, i = [], 0
            for tok in tokens:
                if norm(tok) and i < len(words):
                    fixed.append(words[i]); i += 1
                elif fixed:
                    fixed[-1]["word"] += " " + tok
            words[:] = fixed
    return timed


def snap_to_onsets(vocals: Path, timed: list[list[dict]], first_only: bool = False) -> list[list[dict]]:
    """Whisper tends to stretch a line's first word back over the instrumental gap before it.
    If the isolated vocals are silent where a word supposedly starts, move its start to
    where the singing actually begins."""
    import soundfile as sf

    audio, sr = sf.read(vocals)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    hop = int(sr * 0.02)
    frames = audio[: len(audio) // hop * hop].reshape(-1, hop)
    level = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    singing = level > np.percentile(level, 90) - 25
    for words in timed:
        for w in words[:1] if first_only else words:
            a, b = int(w["start"] / 0.02), int(w["end"] / 0.02) - 7
            if b - a < 15:  # short words are fine
                continue
            # Last point inside the word where the voice comes back after >= 0.2s of quiet
            # (the tail of the previous note may still be ringing at the word's nominal start).
            onset, quiet = None, 0
            for k in range(a, b):
                if singing[k]:
                    if quiet >= 10:
                        onset = k
                    quiet = 0
                else:
                    quiet += 1
            if onset is not None:
                w["start"] = round(onset * 0.02, 3)
    return timed


def fill_held_words(timed: list[list[dict]]) -> list[list[dict]]:
    """A long held note can make Whisper lose a word and drop it at the end of the hold.
    If a low-confidence word starts well after the previous one ends, start it right
    there so the highlight fills across the hold instead of jumping at the end."""
    for words in timed:
        for prev, w in zip(words, words[1:]):
            if w["prob"] < 0.1 and w["start"] - prev["end"] > 1.5:
                w["start"] = prev["end"]
    return timed


def suno_lines(audio: Path) -> list[tuple[float, str]]:
    """(start time, text) of each sung line in the subtitle track Suno embeds in its m4a downloads ([] if none)."""
    srt = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(audio), "-map", "0:s:0", "-f", "srt", "-"],
                         capture_output=True, text=True).stdout
    out = []
    for block in srt.strip().split("\n\n"):
        parts = block.split("\n")
        if len(parts) < 3 or parts[2].strip().startswith("["):
            continue
        h, m, s = parts[1].split(" --> ")[0].replace(",", ".").split(":")
        out.append((int(h) * 3600 + int(m) * 60 + float(s), " ".join(p.strip() for p in parts[2:])))
    return out


def suno_line_starts(audio: Path) -> list[float]:
    return [s for s, _ in suno_lines(audio)]


def anchor_to_suno(audio: Path, timed: list[list[dict]]) -> list[list[dict]]:
    """Trust Suno's own line starts over Whisper's for where each line begins."""
    starts = suno_line_starts(audio)
    if len(starts) != len(timed):
        if starts:
            print(f"Suno line timings don't match the lyrics ({len(starts)} vs {len(timed)}); skipping",
                  file=sys.stderr)
        return timed
    for i, (s, words) in enumerate(zip(starts, timed)):
        if not words or abs(words[0]["start"] - s) < 0.3:
            continue
        if s >= words[0]["end"] - 0.1:
            # Whisper put the whole first word too early; move it to Suno's start, up to the next word.
            nxt = words[1]["start"] if len(words) > 1 else s + 0.5
            if nxt <= s + 0.1:
                continue
            words[0]["start"], words[0]["end"] = round(s, 3), round(nxt, 3)
            continue
        prev = timed[i - 1] if i else []
        if prev and prev[-1]["start"] >= s - 0.1 and len(prev) > 1:
            # Whisper pushed the previous line's last word into this line; put it back after its neighbour.
            prev[-1]["start"] = prev[-2]["end"]
            prev[-1]["end"] = round(min(prev[-1]["start"] + 1.5, s), 3)
        elif prev and prev[-1]["end"] > s:
            prev[-1]["end"] = round(s, 3)
        words[0]["start"] = round(s, 3)
    print(f"Anchored line starts to Suno's timings", file=sys.stderr)
    return timed


def check_timing(timed: list[list[dict]]) -> list[str]:
    """Flag lines whose timing looks suspicious, for a human to review."""
    issues = []
    prev_end = 0.0
    for i, words in enumerate(timed):
        if not words:
            issues.append(f"line {i + 1}: no timing"); continue
        text = " ".join(w["word"] for w in words)
        dur = words[-1]["end"] - words[0]["start"]
        squashed = [w["word"] for w in words if w["end"] - w["start"] < 0.04]
        if len(squashed) >= 3:
            issues.append(f"line {i + 1} '{text}': {len(squashed)} words squashed to ~0s")
        if dur > 12:
            issues.append(f"line {i + 1} '{text}': spans {dur:.1f}s (probably drifted)")
        if words[0]["start"] < prev_end - 0.05:
            issues.append(f"line {i + 1} '{text}': starts before the previous line ends")
        low = [w["word"] for w in words if w["prob"] < 0.15]
        if len(low) > len(words) / 2:
            issues.append(f"line {i + 1} '{text}': low confidence")
        prev_end = words[-1]["end"]
    return issues


def onset_envelope(audio: Path, sr: int = 16000, hop: int = 160) -> np.ndarray:
    """Spectral-flux onset strength in 10 ms frames (drum hits, note attacks)."""
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(audio), "-ac", "1", "-ar", str(sr),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32)
    n = 1024
    idx = np.arange(n)[None, :] + hop * np.arange((len(x) - n) // hop)[:, None]
    mag = np.log1p(100 * np.abs(np.fft.rfft(x[idx] * np.hanning(n), axis=1)))
    flux = np.maximum(np.diff(mag, axis=0), 0).sum(axis=1)
    return np.concatenate([[0.0], flux - np.convolve(flux, np.ones(50) / 50, "same")])


def time_offsets(src: Path, dst: Path, win: float = 8.0, step: float = 2.0,
                 max_lag: float = 3.0) -> tuple[np.ndarray, np.ndarray, float]:
    """How far `src` runs behind `dst` across the song. Suno's no-vocals/stem downloads are a
    re-render that drifts a few hundred ms from the normal download, so timings learned on one
    need shifting to the other. Compares the instruments both files share, window by window.
    Returns (dst times, offsets in s, median match strength)."""
    a, b = onset_envelope(src), onset_envelope(dst)
    W, S, M = int(win * 100), int(step * 100), int(max_lag * 100)
    times, lags, scores = [], [], []
    for c in range(M + W // 2, min(len(a), len(b)) - M - W // 2, S):
        seg = b[c - W // 2: c + W // 2]
        if seg.std() == 0:
            continue
        cs = [np.corrcoef(a[c - W // 2 + L: c + W // 2 + L], seg)[0, 1] for L in range(-M, M + 1)]
        best = int(np.nanargmax(cs))
        scores.append(cs[best])
        if cs[best] > 0.3:
            times.append(c / 100)
            lags.append((best - M) / 100)
    if len(lags) < 5:
        return np.array([0.0]), np.array([0.0]), float(np.median(scores)) if scores else 0.0
    # The drift changes slowly; drop windows that disagree with their neighbourhood (e.g. an outro
    # that differs between the two renders). np.interp holds the last good value past the ends.
    times, lags = np.array(times), np.array(lags)
    trend = np.array([np.median(lags[max(0, i - 7): i + 8]) for i in range(len(lags))])
    keep = np.abs(lags - trend) < 0.15
    if keep.mean() < 0.8:
        print(f"Warning: timing drift is erratic ({(~keep).sum()} of {len(keep)} windows disagree) — "
              f"check the karaoke video's sync", file=sys.stderr)
    times, lags = times[keep], lags[keep]
    smooth = np.array([np.median(lags[max(0, i - 2): i + 3]) for i in range(len(lags))])
    return times, smooth, float(np.median(scores))


def shift_timings(timed: list[list[dict]], times: np.ndarray, offsets: np.ndarray) -> list[list[dict]]:
    """Move every word from the source file's timeline onto the destination's."""
    move = lambda t: round(max(0.0, t - float(np.interp(t, times, offsets))), 3)
    return [[{**w, "start": move(w["start"]), "end": move(w["end"])} for w in words] for words in timed]


# ---------- rendering ----------

HEAVY = 8                      # Avenir Next Heavy in the .ttc
LINUX_FONTS = {BOLD: "Lato-Bold.ttf", DEMI: "Lato-Semibold.ttf", MEDIUM: "Lato-Medium.ttf", HEAVY: "Lato-Black.ttf"}
INK = (255, 255, 255)          # unsung lyrics
OUTLINE = (10, 10, 18)
PAN = 70                       # px the background drifts


def font(size: int, face: int = BOLD) -> ImageFont.FreeTypeFont:
    if Path(FONT).exists():
        try:
            return ImageFont.truetype(FONT, size, index=face)
        except OSError:
            return ImageFont.truetype(FONT, size, index=BOLD)
    return ImageFont.truetype("/usr/share/fonts/truetype/lato/" + LINUX_FONTS[face], size)  # no Avenir off macOS


def outlined(text: str, f: ImageFont.FreeTypeFont, fill, sw: int, shadow: bool = True) -> tuple[Image.Image, int]:
    """Text with a thick dark outline and a soft drop shadow, on a transparent layer. Returns (layer, pad)."""
    asc, desc = f.getmetrics()
    pad = sw + 16
    size = (int(f.getlength(text)) + 2 * pad, asc + desc + 2 * pad)
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).text((pad, pad + asc), text, font=f, fill=fill, stroke_width=sw,
                               stroke_fill=OUTLINE, anchor="ls")
    if not shadow:
        return layer, pad
    sh = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).text((pad + 3, pad + asc + 6), text, font=f, fill=(0, 0, 0, 150), stroke_width=sw,
                            stroke_fill=(0, 0, 0, 150), anchor="ls")
    return Image.alpha_composite(sh.filter(ImageFilter.GaussianBlur(6)), layer), pad


def blit(frame: Image.Image, layer: Image.Image, xy: tuple[int, int], alpha: float = 1.0) -> None:
    """Draw an RGBA layer onto the RGB frame at some opacity."""
    if alpha <= 0.01 or layer.width == 0:
        return
    mask = layer.getchannel("A")
    if alpha < 0.99:
        mask = mask.point(lambda v: int(v * alpha))
    frame.paste(layer, xy, mask)


def make_background(cover: Image.Image) -> Image.Image:
    """Blurred cover, darkened towards the edges, a little larger than the frame so it can drift."""
    bw, bh = W + 2 * PAN, H + 2 * PAN
    scale = max(bw / cover.width, bh / cover.height)
    bg = cover.resize((int(cover.width * scale) + 1, int(cover.height * scale) + 1), Image.LANCZOS)
    bg = bg.crop(((bg.width - bw) // 2, (bg.height - bh) // 2, (bg.width - bw) // 2 + bw, (bg.height - bh) // 2 + bh))
    bg = bg.filter(ImageFilter.GaussianBlur(45))
    yy, xx = np.mgrid[0:bh, 0:bw]
    r = np.sqrt(((xx - bw / 2) / (bw / 2)) ** 2 + ((yy - bh / 2) / (bh / 2)) ** 2)
    shade = 0.48 - 0.25 * np.clip(r - 0.35, 0, 1)
    return Image.fromarray((np.asarray(bg, np.float32) * shade[..., None]).clip(0, 255).astype(np.uint8))


def bg_at(big: Image.Image, t: float) -> Image.Image:
    x = PAN + PAN * np.sin(2 * np.pi * t / 53)
    y = PAN + PAN * 0.6 * np.sin(2 * np.pi * t / 71 + 1)
    return big.crop((int(x), int(y), int(x) + W, int(y) + H))


def rounded(img: Image.Image, radius: int) -> Image.Image:
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, *img.size), radius, fill=255)
    out = img.convert("RGBA")
    out.putalpha(mask)
    return out


def title_card(cover: Image.Image, title: str, artist: str, color, tag: str) -> Image.Image:
    """Full-frame overlay: cover art, big title, artist and a coloured tag."""
    card = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    art = rounded(cover.resize((400, 400), Image.LANCZOS), 24)
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle((W // 2 - 200, 112, W // 2 + 200, 512), 24, fill=(0, 0, 0, 160))
    card = Image.alpha_composite(card, sh.filter(ImageFilter.GaussianBlur(18)))
    card.alpha_composite(art, (W // 2 - 200, 100))
    size = 96
    while size > 50 and font(size, HEAVY).getlength(title) > W - 200:
        size -= 4
    t, pad = outlined(title, font(size, HEAVY), INK, max(4, size // 14))
    card.alpha_composite(t, ((W - t.width) // 2, 560 - pad))
    a, pad = outlined(artist, font(50, DEMI), (235, 235, 235), 3)
    card.alpha_composite(a, ((W - a.width) // 2, 560 + size + 24 - pad))
    f = font(34, HEAVY)
    tw = int(f.getlength(tag))
    y = 560 + size + 120
    d = ImageDraw.Draw(card)
    d.rounded_rectangle((W // 2 - tw // 2 - 34, y, W // 2 + tw // 2 + 34, y + 62), 31, fill=(*color, 255))
    d.text((W // 2, y + 31), tag, font=f, fill=OUTLINE, anchor="mm")
    return card


def header(cover: Image.Image, title: str, artist: str) -> Image.Image:
    """Small cover + title in the top-left corner while lyrics play."""
    layer = Image.new("RGBA", (1100, 190), (0, 0, 0, 0))
    layer.alpha_composite(rounded(cover.resize((110, 110), Image.LANCZOS), 12), (60, 50))
    t, pad = outlined(title, font(40, HEAVY), INK, 3)
    layer.alpha_composite(t.crop((0, 0, min(t.width, 900), t.height)), (195 - pad, 50 - pad))
    a, pad = outlined(artist, font(30, DEMI), (220, 220, 220), 2)
    layer.alpha_composite(a, (195 - pad, 105 - pad))
    return layer


class LineArt:
    """A lyric line pre-rendered unsung (white) and sung (colour), plus each word's x-extent."""

    def __init__(self, words: list[dict], color, max_width: int = W - 220, size: int = 96):
        text = " ".join(w["word"] for w in words)
        while size > 48 and font(size, HEAVY).getlength(text) > max_width:
            size -= 2
        f = font(size, HEAVY)
        sw = max(4, size // 12)
        self.base, pad = outlined(text, f, INK, sw)
        self.sung, _ = outlined(text, f, color, sw)
        self.width, self.height = self.base.size
        self.pad = pad
        self.spans = []
        for k, w in enumerate(words):
            x0 = pad + (f.getlength(" ".join(v["word"] for v in words[:k]) + " ") if k else 0)
            x1 = x0 + f.getlength(w["word"])
            self.spans.append((x0 - sw, x1 + sw, w["start"], w["end"]))

    def wipe_x(self, t: float) -> float:
        """How far (px) the sung colour should extend at time t."""
        x = 0.0
        for x0, x1, s, e in self.spans:
            if t >= e:
                x = x1
            elif t > s:
                return x0 + (x1 - x0) * (t - s) / max(e - s, 1e-3)
            else:
                break
        return x


def plan(timed: list[list[dict]]) -> tuple[list, list, list, list, list]:
    """When each line appears and disappears, which slot (top/bottom) it uses, and how long
    the countdown before it runs (0 for lines that follow straight on)."""
    n = len(timed)
    starts = [w[0]["start"] for w in timed]
    ends = [w[-1]["end"] for w in timed]
    first = [i == 0 or starts[i] - ends[i - 1] >= LONG_GAP for i in range(n)]
    block = []
    for i in range(n):
        block.append(i if first[i] else block[-1])
    last_of = {}
    for i in range(n):
        last_of[block[i]] = i
    show, hide, slot, count = [], [], [], []
    for i in range(n):
        b = block[i]
        before = starts[b] - (ends[b - 1] if b else 0.0)
        lead = min(LEAD_IN, max(1.5, before - 2.0))
        count.append(lead if i == b else 0.0)
        show.append(starts[b] - lead - 0.8 if i - b < 2 else ends[i - 2] + 0.05)
        replaced = i + 2 <= last_of[b]
        hide.append(ends[i] + 0.3 if replaced else ends[last_of[b]] + 0.6)
        slot.append((i - b) % 2)
    return show, hide, slot, count, starts


def render_video(cover: Image.Image, title: str, artist: str, timed: list[list[dict]], out: Path,
                 duration: float, color, lead: float, tag: str) -> None:
    """Draw every frame and encode a silent video (audio is muxed in afterwards)."""
    timed = [w for w in timed if w]
    big = make_background(cover)
    card = title_card(cover, title, artist, color, tag)
    head = header(cover, title, artist)
    arts = [LineArt(words, color) for words in timed]
    show, hide, slot, count, starts = plan(timed)
    slot_y = [570, 750]
    FADE = 0.3

    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "pipe:", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
         "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    total = int(duration * FPS)
    for n in range(total):
        t = n / FPS
        tl = t + lead  # the lyrics run slightly ahead so the eye gets each word just before the ear
        frame = bg_at(big, t)
        intro = tl < show[0]
        outro = tl > hide[-1]
        # title card: fades out before the first line, back in after the last
        ca = (min(1.0, (show[0] - tl) / 0.6) if intro and show[0] > 1.5 else
              min(1.0, (tl - hide[-1]) / 0.8) if outro else 0.0)
        blit(frame, card, (0, 0), ca)
        blit(frame, head, (0, 0), 1.0 - ca)
        visible = False
        for i, a in enumerate(arts):
            if not (show[i] <= tl < hide[i]):
                continue
            visible = True
            alpha = min(1.0, (tl - show[i]) / FADE, (hide[i] - tl) / FADE)
            x, y = (W - a.width) // 2, slot_y[slot[i]] - a.height // 2
            blit(frame, a.base, (x, y), alpha)
            wx = int(a.wipe_x(tl))
            if wx > 0:
                blit(frame, a.sung.crop((0, 0, min(wx, a.width), a.height)), (x, y), alpha)
            if count[i] and starts[i] - count[i] <= tl < starts[i]:
                draw_countdown(frame, (starts[i] - tl) / count[i], x + a.pad, y + a.pad - 26, color)
        if not (visible or intro or outro):
            nxt = next((s for s in show if s > tl), tl)
            prev = max((h for h in hide if h <= tl), default=0.0)
            draw_break(frame, t, (tl - prev) / max(nxt - prev, 1e-3), color)
        proc.stdin.write(frame.tobytes())
        if n % (FPS * 15) == 0:
            print(f"  rendering {t:5.0f}s / {duration:.0f}s", file=sys.stderr)
    proc.stdin.close()
    if proc.wait() != 0:
        sys.exit("ffmpeg failed")


def mux(video: Path, audio: Path, out: Path, duration: float) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-i", str(audio),
                    "-t", f"{duration:.3f}", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                    "-b:a", "256k", "-movflags", "+faststart", str(out)], check=True)


def draw_countdown(frame: Image.Image, frac: float, x: int, y: int, color) -> None:
    """Four dots above the next line; one goes out each quarter of the lead-in, the last as singing starts."""
    d = ImageDraw.Draw(frame)
    for k in range(4):
        if frac > k / 4:
            d.ellipse((x + k * 46 - 3, y - 15, x + k * 46 + 27, y + 15), fill=OUTLINE)
            d.ellipse((x + k * 46, y - 12, x + k * 46 + 24, y + 12), fill=color)


def draw_break(frame: Image.Image, t: float, progress: float, color) -> None:
    """Instrumental break: a soft 'music' label with pulsing dots and a bar filling towards the next line."""
    d = ImageDraw.Draw(frame)
    for k in range(3):
        a = 0.5 + 0.5 * np.sin(t * 3 - k * 0.8)
        c = tuple(int(v * (0.35 + 0.65 * a)) for v in INK)
        d.ellipse((W // 2 - 70 + k * 60, 700, W // 2 - 50 + k * 60, 720), fill=c)
    x0, x1, y = W // 2 - 260, W // 2 + 260, 770
    d.rounded_rectangle((x0, y, x1, y + 8), 4, fill=(70, 70, 80))
    d.rounded_rectangle((x0, y, x0 + int((x1 - x0) * min(1.0, max(0.0, progress))), y + 8), 4, fill=color)


# ---------- main ----------

def duration_of(path: Path) -> float:
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                 "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout)


def finish_timings(vocals: Path, timed: list[list[dict]]) -> list[list[dict]]:
    """Let each word run up to the next one (aligners often end a held vowel early),
    then cut long words where the voice actually stops."""
    for words in timed:
        for w, nxt in zip(words, words[1:]):
            if 0 < nxt["start"] - w["end"] < 0.6:
                w["end"] = nxt["start"]
    return trim_held_ends(vocals, timed)


def main() -> None:
    p = argparse.ArgumentParser(description="Make a karaoke video from a Suno song.")
    p.add_argument("song", help="suno.com song/share link, or a downloaded Suno audio file")
    p.add_argument("--audio", help="Audio file (needed when the song is private)")
    p.add_argument("--image", help="Cover image to use instead of Suno's (its API can return an outdated cover)")
    p.add_argument("--title", help="Title to show instead of Suno's (also names the output folder)")
    p.add_argument("--backing", help="Suno 'No Vocals' download for the karaoke video (backing vocals kept; "
                                     "timings get shifted to match its drift). Found automatically when a "
                                     "'<song> - No Vocals' file sits next to the song or in ~/Downloads; "
                                     "without one, the Demucs instrumental is used")
    p.add_argument("--timing", choices=["auto", "best", "suno", "mms", "whisper"], default="auto",
                   help="Word timing source: Suno's own (needs SUNO_TOKEN or a cached suno_aligned.json), "
                        "the MMS forced aligner, best (per line, whichever of those two fits the voice), or Whisper. "
                        "auto = best if Suno timings are available, else mms")
    p.add_argument("--compare", action="store_true",
                   help="Time the song with suno, mms and best, report how they differ, and render a "
                        "with-vocals video for each")
    p.add_argument("--lead", type=float, default=0.15, help="Seconds the highlight runs ahead of the voice")
    p.add_argument("--color", default="#3ec6ff", help="Colour of sung words")
    p.add_argument("--model", default="medium.en", help="Whisper model (for --timing whisper)")
    p.add_argument("--realign", action="store_true", help="Ignore saved timings")
    p.add_argument("--preview", type=float, help="Only render the first N seconds")
    args = p.parse_args()
    color = ImageColor.getrgb(args.color)

    song_file = Path(args.song).expanduser()
    if song_file.is_file():
        clip = song_from_file(song_file)
        args.audio = args.audio or str(song_file)
    else:
        clip = fetch_song(args.song)
    title, artist = args.title or clip["title"], clip.get("display_name") or clip.get("handle", "")
    workdir = OUTPUT / re.sub(r"[^\w\- ]", "", title).strip()
    workdir.mkdir(parents=True, exist_ok=True)
    audio = find_audio(clip, workdir, args.audio)

    suno = suno_aligned(clip["id"], workdir) if clip.get("id") else []
    if suno:
        lines = [" ".join(w["word"] for w in words) for words in suno]  # as sung, repeats included
    else:
        lines = parse_lyrics(clip["metadata"].get("prompt") or clip["metadata"].get("lyrics") or "")
        sung = [text for _, text in suno_lines(audio)]
        if sung and len(sung) != len(lines):
            # The written lyrics often skip repeats the singer actually sings; Suno's subtitles don't.
            print(f"Using Suno's sung lines ({len(sung)}) instead of the written lyrics ({len(lines)})",
                  file=sys.stderr)
            lines = sung
    if not lines:
        sys.exit("No lyrics found on this song.")
    print(f"{title} — {artist}: {len(lines)} lyric lines", file=sys.stderr)
    cover = Image.open(Path(args.image).expanduser()).convert("RGB") if args.image else fetch_cover(clip)
    cover.save(workdir / "cover.jpg")
    vocals = isolate_vocals(audio, workdir)

    def timings_from(source: str) -> list[list[dict]]:
        path = workdir / f"timings-{source}.json"
        if path.exists() and not args.realign:
            print(f"Using saved timings: {path.name}", file=sys.stderr)
            return json.loads(path.read_text())
        if source == "best":
            timed = pick_best(vocals, timings_from("suno"), timings_from("mms"))
        elif source == "suno":
            if not suno:
                sys.exit("No Suno word timings: set SUNO_TOKEN (see suno_aligned) or use --timing mms")
            timed = finish_timings(vocals, json.loads(json.dumps(suno)))
        elif source == "mms":
            timed = finish_timings(vocals, mms_align(vocals, lines))
        else:
            timed = realign_broken_lines(vocals, lines, align(vocals, lines, args.model),
                                         suno_line_starts(audio), args.model)
            timed = snap_to_onsets(vocals, attach_punctuation(lines, timed))
            timed = fill_held_words(snap_to_onsets(vocals, anchor_to_suno(audio, timed), first_only=True))
        path.write_text(json.dumps(timed, indent=1))
        return timed

    duration = duration_of(audio)
    if args.preview:
        duration = min(duration, args.preview)
    suffix = " - preview" if args.preview else ""

    if args.compare:
        results = {src: timings_from(src) for src in ("suno", "mms", "best")}
        compare_timings(results["suno"], results["mms"], ("suno", "mms"))
        for src, timed in results.items():
            for issue in check_timing(timed):
                print(f"  {src} check: {issue}", file=sys.stderr)
            video = workdir / f"video-{src}.mp4"
            print(f"Rendering {src} timing...", file=sys.stderr)
            render_video(cover, title, artist, timed, video, duration, color, args.lead, "SING-ALONG")
            out = workdir / f"{workdir.name} - {src} timing{suffix}.mp4"
            mux(video, audio, out, duration)
            video.unlink()
            print(f"Done: {out}", file=sys.stderr)
        return

    source = args.timing if args.timing != "auto" else ("best" if suno else "mms")
    saved = workdir / "timings.json"  # the file to hand-edit; reused unless --realign
    if saved.exists() and not args.realign:
        print(f"Using saved timings: {saved.name} (--realign to redo with {source})", file=sys.stderr)
        timed = json.loads(saved.read_text())
    else:
        timed = timings_from(source)
        saved.write_text(json.dumps(timed, indent=1))
    for issue in check_timing(timed):
        print(f"  check: {issue}", file=sys.stderr)

    if not args.backing:
        args.backing = find_backing(audio, clip["title"])
    if args.backing:
        backing = Path(args.backing).expanduser()
        if not is_audio(backing):
            sys.exit(f"Not a readable audio file: {backing}")
        print("Measuring timing drift between the vocal and backing tracks...", file=sys.stderr)
        times, offsets, match = time_offsets(audio, backing)
        if match < 0.4:
            print(f"Warning: the backing track barely matches the song (score {match:.2f}) — "
                  f"is it from the same version?", file=sys.stderr)
        print(f"  drift: {offsets.min() * 1000:+.0f} to {offsets.max() * 1000:+.0f} ms (match {match:.2f})",
              file=sys.stderr)
        backing_timed = shift_timings(timed, times, offsets)
    else:
        backing, backing_timed = vocals.with_name("no_vocals.wav"), timed  # same file, same timeline

    print(f"Rendering video ({source} timing)...", file=sys.stderr)
    video = workdir / "video.mp4"
    render_video(cover, title, artist, timed, video, duration, color, args.lead, "KARAOKE")
    mux(video, audio, workdir / f"{workdir.name} - with vocals{suffix}.mp4", duration)
    if backing_timed is not timed:
        render_video(cover, title, artist, backing_timed, video, duration, color, args.lead, "KARAOKE")
    mux(video, backing, workdir / f"{workdir.name} - karaoke{suffix}.mp4", duration)
    video.unlink()
    print(f"Done: {workdir}", file=sys.stderr)


if __name__ == "__main__":
    main()
