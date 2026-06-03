# TED Class-Disparity Regularizer Added to KRD

This repository is the official KRD source code with one training addition:
the TED class-disparity regularizer is added to KRD's existing student
objective.

## Student Objective

```text
L_student = lamb * L_CE + (1 - lamb) * L_KRD_KD + ted_gamma * L_eq
```

`L_KRD_KD` remains KRD's original reliable sampled distillation loss.
`Com_KD_Prob`, its updated sampling probability, and `sampling_mask` remain
enabled exactly in KRD's student loop.

`L_eq` is the TED squared-hinge class-disparity regularizer:

```text
L_eq = sum_c [R_c - mean(R) - ted_rho]_+^2
```

The class risks use teacher-correct certainty weights on labeled training
samples only.

## Added Hyperparameters

Every block in `param/best_parameters.json` contains:

```json
"ted_gamma": 1,
"ted_rho": 0,
"ted_eps": 1e-8,
"ted_reproducible": 1,
"ted_cache_teacher": 1
```

`ted_gamma` controls the strength of the new regularizer. Set
`"ted_gamma": 0` to recover KRD's original objective.

`ted_reproducible` resets the student random-number stream immediately before
student training, so it is independent of how long teacher training ran.
`ted_cache_teacher` stores the teacher output and KRD reliability initialization
once per dataset, setting, teacher, and seed. Later executions load that fixed
teacher signal instead of repeating CUDA GNN computations that can vary on
GPU. The KRD sampler remains active during student training.

With `ted_gamma` set to zero, `L_eq` is skipped entirely, making the optimized
objective exactly KRD's original student objective.

## Printed Transfer Metrics

For every student run, `src/train.py` now prints:

```text
Equation 5 - Teacher Correct Agreement per class
Equation 6 - Transfer Gap
```

When KRD runs its default five-seed `save_mode=1` configuration, it prints one
final formatted results table containing teacher accuracy, student accuracy,
Equation 6 transfer gap, and Equation 5 for every class. Each table row shows
mean +/- standard deviation and its five per-run values. Accuracy uses the
test result at the best-validation epoch (`test_val`).

## Run

Run from the `src` directory, as required by KRD's relative paths:

```bash
cd src
python train.py --teacher GCN --student MLP --exp_setting 0 --data_mode 0
```

KRD's `data_mode` selects the dataset:

```text
0 cora, 1 citeseer, 2 pubmed, 3 coauthor-cs, 4 coauthor-phy,
5 amazon-photo, 6 amazon-com, 7 ogbn-arxiv
```

For inductive evaluation, use `--exp_setting 1`.

## Reproducible GPU Runs

Use the normal KRD-style command; the JSON settings above enable stabilization:

```bash
cd src
python train.py --teacher GCN --student MLP --exp_setting 0 --data_mode 1
```

The first execution creates files named `fixed_teacher_krd_*.pt` beneath
`../outputs`. Re-running with the same base parameters and seeds reuses those
files, including when tuning `ted_gamma` or `ted_rho`, so the teacher and KRD
reliability signal are held fixed for a fair comparison.

Teacher epoch logs are printed when a cache is created. On a reused-cache run,
the script prints the cache filename and then prints the complete student
training log and final metrics.

To deliberately retrain a new teacher, remove the corresponding
`fixed_teacher_krd_*.pt` cache files before running again. A newly generated
GPU teacher can legitimately produce a different experimental reference; keep
one fixed cache for reported comparisons.
