# Markovinoff

Video textures for sound. Give it a performance video and it plays the piece back along a different path: whenever
the music arrives at a moment that sounds almost exactly like another moment, a Markov chain may jump there, and the
picture cuts with the sound.

It is the video textures idea (Schödl, Szeliski, Salesin & Essa, SIGGRAPH 2000), applied to sound:

1. The sound becomes a log constant-Q spectrogram, and the note onsets become the only places a cut may happen.
2. Every pair of onsets gets a windowed L2 distance between the second of sound around each, as Video Textures
   compares frames, plus a little of the picture's.
3. A random walk plays the recording and, about every 30 seconds, jumps to a cheap match: P(jump i to j) is
   proportional to exp(-C_ij / sigma), with a control term that steers the walk to the real ending. A match only
   counts if its distance is under a fixed limit, so music that repeats itself (a rag, a rondo) gets jumps you can't
   hear, and a piece that never quite repeats gets few jumps or none, rather than rough ones.
4. The sound is spliced with 40 ms equal-power crossfades just before the attacks, and the video is cut on the
   nearest frame, so picture and sound never drift apart.

The page draws the original performance as a timeline under the video. Each arc is a jump. The bright arc is the
next one, and its arrow shows where it lands.

## Try it in your browser

**[andrewboldi.github.io/markovinoff](https://andrewboldi.github.io/markovinoff/)**

Drop in a video file. The analysis runs in the page, so the video never leaves your computer, and the page plays the
new version live, jumping as it goes. This version listens to the sound only (the command below also compares a
little of the picture), takes files but not YouTube links, and has no download button. For those, run it on your
own computer. It has been tested in Chrome; Firefox, Safari and phones have not been tested yet.

## Run it on your own computer

You need [uv](https://docs.astral.sh/uv/) and git. Then one command opens the page in your browser (the first
run takes a minute to download what it needs):

```
uvx --from git+https://github.com/andrewboldi/markovinoff markovinoff
```

Paste a YouTube link or drop in a video. Everything runs on your machine; nothing is uploaded anywhere. Videos over
10 minutes are cut to their first 10 (only that part of a YouTube video is downloaded); to use more, set
`MARKOVINOFF_MAX_SECONDS`, for example `MARKOVINOFF_MAX_SECONDS=1800` for 30 minutes. A 3-minute video takes about a
minute or two.

## Details

- Python 3.10+, with ffmpeg, yt-dlp and Deno coming from PyPI, so there is nothing else to install.
- `markovinoff --port 8000 --no-browser` serves the page without opening a browser.
- The in-browser version's engine (`src/markovinoff/static/engine`) follows the Python one, with a semitone filter
  bank in place of the constant-Q transform. `pytest` runs it with Deno and checks its onsets, attack times, mel
  filters and costs against librosa and the Python engine.
- The video you give it and the working files are deleted as soon as the new version is made, and the new version
  an hour later. Leaving the page partway stops the job.

## Prior work

The idea has a long history: Audio Textures (Lu et al., 2002), Echo Nest's Earworm (2010), The Infinite Jukebox
(Paul Lamere, 2012), Scalable Music (Wenner et al., 2013) and, for performance videos, Strumming to the Beat
(Narasimhan, Ginosar, Owens, Efros & Darrell, 2022).

## License

MIT.
