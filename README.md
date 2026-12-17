# Markovinoff

Video textures for sound. Give it a performance video and it plays the piece back along a different path: whenever
the music arrives at a moment that sounds almost exactly like another moment, a Markov chain may jump there, and the
picture cuts with the sound.

It is the video textures idea (Schödl, Szeliski, Salesin & Essa, SIGGRAPH 2000), applied to sound:

1. The sound becomes a log constant-Q spectrogram, and the note onsets become the only places a cut may happen.
2. Every pair of onsets gets a windowed L2 distance between the second of sound around each, as Video Textures
   compares frames, plus a little of the picture's.
3. A random walk plays the recording and, at good cut points, jumps to a cheap match: P(jump i to j) is
   proportional to exp(-C_ij / sigma), with a control term that steers the walk to the real ending.
4. The sound is spliced with 40 ms equal-power crossfades just before the attacks, and the video is cut on the
   nearest frame, so picture and sound never drift apart.

The page draws the original performance as a timeline under the video. Each arc is a jump. The bright arc is the
next one, and its arrow shows where it lands.

## Run it on your own computer

You need [uv](https://docs.astral.sh/uv/) and git. Then one command opens the page in your browser (the first
run takes a minute to download what it needs):

```
uvx --from git+https://github.com/andrewboldi/markovinoff markovinoff
```

Paste a YouTube link or drop in a video. Everything runs on your machine; nothing is uploaded anywhere. Videos up to
10 minutes work; a 3-minute video takes about a minute or two.

## The hosted page

The same page runs on a free Hugging Face Space. YouTube refuses downloads from cloud servers, so there you upload
a video file instead of pasting a link.

## Details

- Python 3.10+, with ffmpeg, yt-dlp and Deno coming from PyPI, so there is nothing else to install.
- `markovinoff --port 8000 --no-browser` serves the page without opening a browser.
- The video you give it and the working files are deleted as soon as the new version is made, and the new version
  an hour later. Leaving the page partway stops the job.

## Prior work

The idea has a long history: Audio Textures (Lu et al., 2002), Echo Nest's Earworm (2010), The Infinite Jukebox
(Paul Lamere, 2012), Scalable Music (Wenner et al., 2013) and, for performance videos, Strumming to the Beat
(Narasimhan, Ginosar, Owens, Efros & Darrell, 2022).

## License

MIT.
