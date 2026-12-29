# Changes to the original project

The method is the one described in the original report of June 2, 2026. This page lists what was
repaired or added when the project scripts were turned into this package, and what was corrected
in the report.

## Repaired

| Problem in the original scripts | Effect | Now |
|---|---|---|
| The VAD threshold is an absolute level (-45 dBFS), whatever the recording level | Quiet recordings lost most of their speech | Loudness is normalised first (`level_target_db`) |
| A segment ended where the *next* one started | The pause before a speaker change counted as speech of the previous speaker, and the "smallest gap" merge rule always chose the previous segment | A segment ends at its own last speech frame |
| Near the start and end of a file, BIC tested a different frame from the one it reported | Misplaced change points | The window is split exactly at the candidate |
| BIC also ran on windows with fewer frames than features | A singular covariance always looks like a change | Such windows are skipped |
| With `use_covariance`, the covariance part was not normalised | It outweighed the mean and standard deviation of report eq. 11 | Each part has unit length; off by default |
| Recordings without speech | Crash in the feature scaler | Returns no segments |
| Silence at the start or end shorter than 0.5 s | Counted as speech | Only pauses between speech are closed |
| Grid search turned integers into floats | Crash when every parameter in the grid was numeric | Types are kept |
| Grid search wrote a CSV and a figure for every combination | Slow, and it overwrote earlier results | Only the summary and best configuration are written |
| Grid search matched speakers greedily, and could match an unpaired speaker by name | Wrong scores | Optimal one-to-one matching everywhere |
| The AMI comparison accepted `ES2003` and mixed sessions a to d | Four recordings on one timeline | The session letter is required |
| The AMI comparison scored a cropped recording against the whole meeting | Everything after the crop counted as an error | `--start` and `--end` |
| The NeMo script was a Colab export with `!` commands | Not valid Python | `diarize nemo` and a notebook |
| Paths to one computer, file dialogs, hidden warnings | Did not run elsewhere | Command line interface |

## Added

The report describes these parts, but the project folder had no code for them:

- noise cancellation by spectral gating (section 4.2)
- the pyannote.audio run (section 5)
- conversion from Praat TextGrid and RTTM (section 3.2)
- the evaluation of several systems with its tables and figures (sections 6 and 7)

The evaluation was rebuilt from the definitions in the report. Exact numbers can differ from the
original evaluation script where the report leaves a detail open. The diarization error rate is
new.

## Effect on real speech

The original script (with the settings at its end) and the package (with `default.yaml`) were
compared on public recordings with reference labels, given the true number of speakers. Lower DER
is better.

| | Original script | This package |
|---|---:|---:|
| AMI ES2005a, first 306 s, 4 speakers: DER | 72.0% | 60.3% |
| of which missed speech | 62.5% | 34.9% |
| of which speaker confusion | 8.5% | 23.1% |
| 13 clips of 30 s from the pyannote.audio repository: DER | 77.0% | 78.0% |
| of which missed speech | 60.0% | 34.7% |
| of which speaker confusion | 11.7% | 24.3% |
| of which false alarms | 5.3% | 19.0% |

The repaired VAD finds much more of the speech. On the meeting this lowers the total error. On the
short clips it does not: the recovered speech is often given to the wrong speaker, and more
non-speech is accepted. Telling speakers apart from MFCC statistics is now the main limit. These
recordings are harder than the one in the report, so the numbers can't be compared with it.

`configs/original.yaml` switches off loudness normalisation and restores the covariance setting,
which comes close to the original behaviour.

## Corrections to the report

`report.pdf` is the revised version of December 29, 2026. Its LaTeX source is in `report-source/`.
The original results in section 7 are unchanged.

- Equation 8 had the opposite sign from the rule below it. It now matches the code.
- The caption of Figure 4 and section 7.3 named pyannote as the system with the most speaker
  confusion. The data shows the classical pipeline.
- Section 4.6 said that short segments are merged only if they are acoustically similar. The code
  always merges them, using similarity first and the pause length second.
- Section 6.1 announced DER values that the report did not contain.
- Section 7 now says that its results refer to one recording and to the original implementation.
- Section 8.2 names two further causes of under-segmentation and over-estimated speech time.
- Section 9 is new: the corrections to the pipeline, the comparison above, and a test of the noise
  cancellation at known noise levels.
