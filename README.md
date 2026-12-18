# suno-karaoke

Turn a Suno song into two sing-along videos: one with the lead vocal, and one karaoke version on
the song's "No Vocals" track. The videos have word-timed lyrics with a colour wipe, countdown dots
before each verse, a title card, and a slowly drifting background made from the cover art.

## How it works

1. **Lyrics and metadata** come from the Suno download (title, lyrics and song id are embedded in
   the M4A) or from the song's suno.com link.
2. **Vocals are isolated** with Demucs (`htdemucs_ft`, on the GPU when there is one).
3. **Word timings** come from two sources, and the better one is picked line by line:
   - `suno`: the timings Suno's own player uses. These need you to be logged in (see below).
   - `mms`: torchaudio's MMS forced aligner (wav2vec2, the method WhisperX uses) run on the
     isolated vocals.

   A line that neither source can place over actual singing is dropped. Single words are re-timed
   when the two sources disagree and the audio clearly backs one of them.
4. **Frames are drawn** with Pillow and encoded with ffmpeg. The karaoke track is lined up with
   the vocal track to correct drift between Suno's separate downloads.

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- ffmpeg
- An NVIDIA GPU is optional but makes Demucs and the aligner much faster.

```sh
uv sync
```

## Usage

Download two files from Suno for each song: the full song, and the "No Vocals" version (saved as
`<Title> - No Vocals.m4a`, next to the song or in `~/Downloads`).

```sh
uv run karaoke.py ~/Downloads/"Song Title.m4a"                 # both videos
uv run karaoke.py song.m4a --image cover.jpg                    # use your own cover art
uv run karaoke.py song.m4a --preview 60                         # quick 60 s test render
uv run karaoke.py song.m4a --compare --preview 60               # suno vs mms vs best timing
uv run karaoke.py song.m4a --lead 0.2 --color "#ff5fa2"         # highlight earlier / another colour
uv run karaoke.py song.m4a --realign                            # redo timings, ignoring timings.json
```

Output goes to `output/<Title>/`: `<Title> - with vocals.mp4` and `<Title> - karaoke.mp4`.
Timings are saved in `output/<Title>/timings.json`. You can edit that file by hand and re-run the
command to fix individual words.

### Suno word timings

Suno's word timings need the `__session` cookie from a logged-in suno.com browser session. Set it
as `SUNO_TOKEN` for one run; the timings are then cached in `output/<Title>/suno_aligned.json`.
Keep the token out of shell history, logs and git. Without it, use `--timing mms`.

## License

MIT, see [LICENSE](LICENSE).
