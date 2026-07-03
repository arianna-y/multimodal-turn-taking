# Predicting Conversational Turn-Taking with Multimodal Fusion

Does adding vision and interpersonal-coordination cues improve end-of-turn
prediction in naturalistic face-to-face dyadic conversation, or is audio enough?
Graduate research project for **CSCI 535 (Multimodal Probabilistic Learning) at
USC**, using Meta's **Seamless Interaction** corpus.

**Authors:** Rasika Ramanan, Arianna Yuan, Kaitlin Zareno, Gerardo Huerta.

## Task

We frame **end-of-turn prediction** as a three-class horizon-curve problem. At
each candidate point during the speaker's turn, the model observes a fixed
2-second context window and predicts the conversational outcome over a forward
horizon tau, into one of:

- **HOLD**: the current speaker keeps the floor
- **YIELD**: the floor transfers to the partner
- **BACKCHANNEL**: the listener produces a short acknowledgment ("mm-hm", "yeah")
  without taking the floor

Models are trained at tau = 400 ms and evaluated without retraining across the
horizon grid tau in {100, 200, 400, 500, 800, 1600} ms. Ground-truth labels are
derived from Silero VAD segments and WhisperX word-aligned transcripts, with
tuned thresholds for backchannel duration and word count and for yield-offset
tolerance.

## Approach

We compared **modality ablations** against **five fusion architectures** (Early
Fusion, Neural-Concat, Self-Attention, Cross-Attention, and Self+Cross-Attention),
combining three per-participant feature streams:

- **CPC** self-supervised audio embeddings (256-dim at 100 fps)
- **OpenFace** visual features (23-dim at 30 fps: action units, head pose, gaze)
- **windowed cross-correlation (WCC)** coordination features capturing
  interpersonal synchrony, in both a 19-dim summary form and a continuous
  lag-by-feature tensor

The full ablation suite covers 24 experiments across five blocks (Standard,
Standard + Self-Attention, Standard + Cross-Attention, Coordination, and
Coordination + Self-Attention).

## Key finding

**Audio dominates this task, and visual / coordination cues add only marginal,
architecture-dependent gains.** At the 400 ms horizon, the best full model
(Self-Attention over the full dyad plus continuous WCC) reached a **macro-F1 of
0.707**, essentially tied with the best **audio-only** model (Self-Attention
Audio Dyad, macro-F1 **0.705**). Vision-only configurations fell off sharply.
This small gain contrasts with prior multimodal turn-taking work such as MM-VAP,
which reports a +5-point improvement on a videoconferencing corpus; on this
face-to-face corpus, speech carries almost all of the short-horizon signal.
Per-class horizon curves and the full 24-experiment table are in `results/`.

## My role

I led the **label-threshold analysis**, establishing the backchannel duration
cap (at most 500 ms, at most 2 words) and the yield-offset tolerance used in the
primary label scheme. I designed and implemented **two cross-attention fusion
architectures** built on top of the team's self-attention block (cross-attention
only, and self-attention followed by cross-attention), which enable the SCA and
SSCA ablation conditions. I also authored the literature review on backchannel
and yield labeling conventions, ran training and evaluation across the modality
configurations for the main results table, and coordinated the backchannel-label
ablation experiment.

## Repository structure

```
report.pdf   the final paper
manifests/   the naturalistic-subset interaction manifest
results/     per-experiment metrics that the figure/table generator reads
scripts/     data download, feature extraction, fusion models, training, figures
```

### `results/`

- **`data_for_figs_tau_400.csv`** one row per experiment (24 total), metrics
  pinned to the 400 ms training horizon
- **`data_for_figs_tau_sweep.csv`** one row per (experiment x horizon) pair
  capturing metric trajectories across the full horizon grid

### `scripts/`

- **`build_manifest.py`** assembles the manifest; assigns 70/15/15
  train/val/test splits via participant-component LPT bin-packing
- **`download_audio_from_manifest.py`**, **`download_video_from_manifest.py`**,
  **`download_vad_and_transcript_from_manifest.py`**,
  **`download_annotated_interactions.py`** pull per-participant audio, video,
  Silero VAD, and WhisperX transcripts for the manifest
- **`build_labeled_windows_from_manifest.py`** creates per-horizon HOLD /
  YIELD / BACKCHANNEL labels from VAD + WhisperX
- **`splice_wavs.py`** slices each wav into 2-second windows
- **`extract_cpc_from_manifest.py`** runs CPC over every spliced wav
- **`fusion_lib.py`** core library: sample enumeration, DataLoader construction,
  the fusion model families, training/eval loops, and the horizon-sweep helper
- **`fusion_runner.py`** runs one ablation block end-to-end
- **`fusion_experiments.ipynb`** orchestrator notebook defining the five-block
  experiment matrix and writing JSON results
- **`gen_tables_figs.py`** generates the paper figures and tables

### `scripts/coordination/`

- **`extract_coordination_windows.py`** turns per-participant OpenFace features
  into per-window per-dyad continuous coordination arrays via WCC over a lag grid
- **`extract_coordination.ipynb`** computes per-(horizon, lag) coordination
  features from those arrays
- **`coordination_summary_stats.py`**, **`coodination_window_summary_stats.py`**
  join coordination features against per-horizon labels and emit labeled rows
  plus per-class summary statistics

> Note: the coordination scripts originally hard-coded a local absolute path.
> They now use a relative `BASE_DIR = "data"` that you can point at your own data
> root.

## Data

**No Seamless Interaction data is included in this repository.** The corpus is
distributed by Meta under its own license; the download scripts fetch the audio,
video, VAD, and transcript files listed in `manifests/manifest.csv`.
