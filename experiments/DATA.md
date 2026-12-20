# Data outside git

The code, the paper and the task builders are in git. The runs' outputs are not: they are too large for it, and
`experiments/run/all.sh` makes them again. A copy is kept anyway, so that every number and figure can be re-scored
without a GPU, and so that a later analysis of the same runs does not need the runs again.

## What is kept

| Folder | Size | Files | What it holds | Needed for |
|---|---|---|---|---|
| `experiments/results/` | 19 GB | 5,625 | every run's output (json and npz), the saved directions (`*/dirs/`), and the scorers' outputs | re-scoring the paper (`score/score_all.sh`); new analyses of the same runs |
| `experiments/data/` | 394 MB | 4,691 | the task data each model ran on | re-running or re-scoring on exactly the same pairs |
| `experiments/causalgym/rerun/released/logs/released/`, `.../fixed/logs/fixed/` | 3.8 GB | 210 | CausalGym's own code, run as released and with the two-line position fix | re-scoring arXiv v1's Appendix E.2 and Figure 13 (`score/score_causalgym_rerun.py`); the current version does not use it |
| `experiments/logs/`, except the folder below | 21 MB | 4,075 | each run's log | provenance |
| `experiments/logs/ucloud_2026-10/` | 100 MB | 4,479 | the October GPU job's queue logs (`queue/`) and its runner's done, failed and run records (`matrix/`) | provenance: which unit ran when, on which code, with which output hash |

The October records sit under `logs/`, not under `matrix/done/`, because `matrix/run.py` resumes from
`matrix/done/` and would otherwise treat those units as done.

Copies: this Mac (the working copy) and Drive (the backup, `whose-effect-dev/experiments/` with the same paths). The
October GPU job's own copy on UCloud is not kept up to date and may expire.

## Checking a copy

From the repository root, `shasum -a 256 -c experiments/SHA256SUMS.data` checks every file in the table. Each map's json
also records the sha256 of its npz and of its directions (`npz_sha256`, `dirs_sha256`).

Checked on 16 Dec 2026, against the GPU job's files:

- All 654 maps inside the network: every npz and every directions file matches the sha256 its run recorded. 468
  directions files were only on the job and are now here.
- The CausalGym re-run: all 210 outputs are byte-identical to the job's. Re-scoring them reproduces
  `results/score_causalgym_rerun.json`. One interval end differs in its 16th digit (floating-point summation order); the
  paper's file was kept.
- Every other output on the job is here, or was rewritten here on 22 Oct (the json files a few bytes longer after the
  move to this tree), or is an early pilot read by no script in this tree (see below).

## Not kept

- Python environments, pip and Hugging Face caches, and model weights: `run/setup.sh` and `run/download.py` rebuild them
  at the pinned versions and revisions.
- Early pilot outputs of the October job (`route_*`, `door_*`, `label_mass_*`, `readout_budget/`, old `score_*` files):
  superseded by the outputs above, and read by no script here.
- The October job's five copies of the old code tree, and its code-sync patches: the code's history is in git.
