# Data

Nothing in this folder except this file is tracked by Git. Suggested layout:

```
data/
├── raw/            recordings (.wav, .mp3, ...)
├── annotations/    references (.TextGrid, .rttm, .csv)
└── ami/segments/   AMI manual annotations (*.segments.xml)
```

**Own recordings.** Clean and noisy Turkish conversations, annotated in Praat. They are private.

**AMI Meeting Corpus.** Audio and annotations can be downloaded from
<https://groups.inf.ed.ac.uk/ami/corpus/>. Take the manual annotations (version 1.6.2) and copy
the `segments` folder here. The project used cropped meetings, for example the first 9 minutes of
ES2003b:

```bash
ffmpeg -i ES2003b.Mix-Headset.wav -t 540 -ac 1 -ar 16000 data/raw/ES2003b_first_9min.wav
diarize convert data/ami/segments data/annotations/ES2003b_first_9min.csv --ami ES2003b --end 540
```

**Annotating in Praat.** Use one interval tier with the speaker name as the label, leave silence
empty, and label simultaneous speech `OVERLAP`. With one tier per speaker, add
`--tier-per-speaker` when converting.
