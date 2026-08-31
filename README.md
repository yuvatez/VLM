# Progress VLM: Suturing Progress Experiment

This project implements the assignment workflow for **JIGSAWS Suturing only**.
It does not use Needle Passing or Knot Tying trials, does not derive semantic
progress from gestures, and does not simulate model outputs from labels.

## Required data layout

Place the JIGSAWS Suturing task under `data/Suturing/`:

```
data/Suturing/
  video/Suturing_B001_capture1.avi
  kinematics/AllGestures/Suturing_B001.txt
  transcriptions/Suturing_B001.txt
```

Choose eight complete trials from at least four participants: four development
trials and four held-out evaluation trials. The command validates this split.

## 1. Create observations and the annotation template

```bash
venv/bin/python run_experiments.py template
```

The generated JSON/CSV samples every two seconds and records the video frame,
gesture, and synchronized kinematic sample index. Review the video and add
extra rows immediately before and after successful grasp, puncture, passage,
receiving-instrument grasp, and extraction. Fill each row's `completed_passes`,
`progress_state`, and `notes` manually. Gesture is context only, never a label.

## 2. Compare prompts only on development trials

Run the development evaluation:

```bash
venv/bin/python run_experiments.py development
```

This evaluates the baseline plus four prompt variants and writes per-prompt
prediction JSON files and a comparison table to `results/`.

## 3. Freeze one prompt and evaluate it on held-out trials

Evaluate the baseline vs. frozen prompt on held-out trials. Each execution automatically cycles through all dataset video capture sequences in exact dataset order (`Suturing_B001 Capture 1` $\rightarrow$ `Suturing_B001 Capture 2` $\rightarrow$ `Suturing_B002 Capture 1` $\rightarrow$ `Suturing_B002 Capture 2` $\dots$ through `I005`):

```bash
venv/bin/python run_experiments.py evaluation
```

You can also explicitly specify a target video trial and camera capture view:

```bash
venv/bin/python run_experiments.py evaluation --trial Suturing_B002 --capture 2
```

The evaluation outputs per-video prediction logs with capture indicators, baseline vs. refined accuracy, state MAE, per-state accuracy, confusion matrix data, top error rankings, and event accuracy.


