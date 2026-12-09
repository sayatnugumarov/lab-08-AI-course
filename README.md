# shoplearn: a shop learner that remembers

[![tests](https://github.com/sayatnugumarov/lab-08-AI-course/actions/workflows/tests.yml/badge.svg)](https://github.com/sayatnugumarov/lab-08-AI-course/actions/workflows/tests.yml)

Lab 08, Reinforcement Learning, Narxoz University.

`shoplearn` trains tabular Q-learning on the one-product shop of Lab 07 (with a delivery fee),
saves everything it learned in a checkpoint file, and can **continue in a later session exactly
where it stopped**: training A days and then resuming for B days gives the same table, bit for
bit, as training A + B days in one go, and the earlier days are not replayed. It also scores a
checkpoint against the optimum and compares the three routes of Lab 07.

The learning functions are my Lab 07 code (`shoplearn/learners.py`, unchanged); the shop and the
comparison harness are the supplied `lab08_core.py` (unchanged).

## Install

You need **Python 3.12** and git.

```bash
git clone https://github.com/sayatnugumarov/lab-08-AI-course.git
cd lab-08-AI-course
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins every package with `==`. Run all commands below from the repository
root; no further install step is needed.

## Train, resume, evaluate

Train for 3000 days with a delivery fee of 200 tenge and seed 0:

```bash
python -m shoplearn train --fee 200 --days 3000 --seed 0 --out run.ckpt
```

Score the greedy policy of the saved table (prints one JSON object):

```bash
python -m shoplearn evaluate run.ckpt
```

```json
{"days_trained": 3000, "fee": 200, "seed": 0, "score": 5432.083278649931, "optimum": 6065.478214693594, "regret": 633.3949360436627, "policy": [5, 6, 0, 0, 3, 0, 0, 0, 0, 0, 0], "q_sha256": "4f2ac755e264f344c307850fb76e1e3117f0dba68d107bd7dea6d772be812180", "rule": "irregular", "alpha": 0.5, "half_life": 50.0, "epsilon": 0.2, "gamma": 0.95}
```

Continue the same run for 27000 more days. `--fee` and `--seed` must match the checkpoint;
`--out` may be the same file:

```bash
python -m shoplearn train --fee 200 --days 27000 --seed 0 --resume run.ckpt --out run.ckpt
python -m shoplearn evaluate run.ckpt
```

```json
{"days_trained": 30000, "fee": 200, "seed": 0, "score": 6006.553309045128, "optimum": 6065.478214693594, "regret": 58.92490564846594, "policy": [5, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0], "q_sha256": "40c5a27d43284888e0b138433eaa2f60412a0eae4fbf6f9b4899033f509540f0", "rule": "order up to 5 when stock <= 1", "alpha": 0.5, "half_life": 50.0, "epsilon": 0.2, "gamma": 0.95}
```

To see that a resumed run is the same run, train 1700 days, resume for 1300, and compare the
`q_sha256` with the 3000-day run above: it is `4f2ac755…2180` both times.

```bash
python -m shoplearn train --fee 200 --days 1700 --seed 0 --out split.ckpt
python -m shoplearn train --fee 200 --days 1300 --seed 0 --resume split.ckpt --out split.ckpt
python -m shoplearn evaluate split.ckpt
```

### All options of `train`

| argument | meaning | allowed | default |
|---|---|---|---|
| `--fee` | delivery fee (`order_fixed_cost`) | integer ≥ 0 | required |
| `--days` | days to train in this run | integer ≥ 1 | required |
| `--seed` | seed of the run | integer ≥ 0 | required |
| `--out` | checkpoint to write | path | required |
| `--resume` | checkpoint to continue from | path | none (new run) |
| `--alpha` | first step size | (0, 1] | 0.5, or the saved value |
| `--half-life` | step-size half-life in visits | > 0, `inf` allowed | 50, or the saved value |
| `--epsilon` | exploration | [0, 1] | 0.2, or the saved value |

With `--resume`, any of `--fee`, `--seed`, `--alpha`, `--half-life`, `--epsilon` that differs
from the checkpoint is an error. The discount factor is γ = 0.95 everywhere.

## Compare the three routes of Lab 07

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

prints one JSON object with the optimum and one entry per route (order-up-to sweep, value
iteration, Q-learning), with the fields of `Comparison.rows()` except the wall-clock time, so
that the same command always prints the same output.

## When something is wrong

A missing argument or one out of range, a checkpoint that is missing, truncated, edited or of
another format version, and a resume whose settings do not match all end the same way: a
non-zero exit code, one line on standard error saying what is wrong, no traceback, and `--out`
is not written (an existing `--out` is left as it was).

```text
$ python -m shoplearn train --fee 100 --days 10 --seed 0 --resume run.ckpt --out bad.ckpt
shoplearn: error: settings do not match the checkpoint run.ckpt: --fee 100 (checkpoint has 200)
```

Exit code 2 means a bad argument (reported by `argparse`), 1 a checkpoint or file problem.

## Run the tests

```bash
python -m pytest
```

The tests check, among other things, that a fresh run gives the table of
`lab08_core.run_q_learning` bit for bit, that every split A + B of a run gives the same
checkpoint as one run of A + B days, that a resume steps the shop only for the new days, and
that every kind of bad input above is refused. GitHub Actions runs them on every push
(`.github/workflows/tests.yml`).

## The checkpoint file

One JSON object, `{"format": "shoplearn-checkpoint", "version": 1, "sha256": …, "body": …}`.
The body holds the settings, the days trained, the table Q (`null` for orders that do not fit),
the visit counts that set the step size, the shop's `get_state()` and the state of the agent's
random generator; `sha256` is the hash of the body, so a damaged file is refused. Why these and
nothing else is explained in [`DESIGN.md`](DESIGN.md). Checkpoints (`*.ckpt`) are ignored by git.

## Layout

```
lab08_core.py           the shop and the Lab 07 harness (supplied, unchanged)
shoplearn/
  learners.py           bellman_backup, epsilon_greedy, q_update (my Lab 07 code, unchanged)
  training.py           Settings and Learner: the Q-learning loop with its state on an object
  checkpoint.py         save / load, format version, checksum, atomic write
  evaluation.py         evaluate and compare reports
  cli.py, __main__.py   the command line
tests/                  pytest suite
.github/workflows/      CI
DESIGN.md               design notes and AI-use declaration
```
