# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Settings: fee, seed, alpha, half-life, epsilon | Saved | They define the run. A resume must use the same ones, so they are checked against the command line, and `evaluate` reports fee and seed from them. |
| Days trained over all sessions | Saved | `evaluate` reports it, and nothing else in the file tells the total. |
| Table Q, 11 × 11 | Saved (`null` where an order does not fit) | It is what was learned. Rebuilding it would mean replaying every day. |
| Visit count of every (state, action) pair | Saved | The next step size is `alpha / (1 + visits / half_life)`. You can't get the counts back from Q. Without them a resumed run would take larger steps and drift away from the one-go table. They must also add up to the days trained, which doubles as a consistency check. |
| The shop: stock on the shelf, day within the 100-day episode, state of its demand generator | Saved (`InventoryEnv.get_state()`) | The next day's demand and the end of the episode depend on them. |
| State of the agent's exploration generator | Saved (`bit_generator.state`) | The next ε-greedy draw depends on it. Reseeding it would change every later choice. |
| Today's state (stock) | Recomputed from the saved shop | The loop resets the shop as soon as an episode is cut off, so the state is always the shop's stock and needs no field of its own. |
| Shop parameters and legality mask | Recomputed from the fee | They are fixed functions of the fee. |
| Greedy policy, score, optimum, regret, `q_sha256` | Recomputed by `evaluate` | They are functions of Q and the fee. Value iteration is deterministic, needs no samples, and is cheap next to training. Saving these would only add values that could disagree with Q. |
| γ = 0.95 | Neither: a constant in the code | The assignment fixes it everywhere. |

**Why not save only the fee, the seed and the number of days, and replay them?** The program is
deterministic, so a replay would give the same table. But the cost of a resume would then grow with the
whole history instead of with the new days. Continuing the 30000-day run printed in the README
for a few more days would mean living all 30000 again first, and every later session costs more
than the one before. The assignment also asks for a program that remembers, not one that
re-derives its memory.

A replay would also break whenever anything it depends on changes between sessions:

- an edit to `learners.py` or `lab08_core.py`;
- a numpy version whose generator or `choice` draws differently;
- a different floating-point summation order.

Any of these silently gives a different table, with no error. A checkpoint ties the
continuation to what was actually learned, and the checksum and format version make any
difference visible.

## 2. Tools and storage

- **Checkpoint format: JSON with a format version and a sha256 of its contents.**
  - Alternative considered: numpy's `.npz`.
  - Why JSON: `get_state()` already returns JSON values, and the generators' states hold 128-bit
    integers that `.npz` could only store as pickled objects. Loading a pickle can run code, so
    `allow_pickle` stays off. JSON writes each float with the shortest text that reads back as
    the same float, so Q survives the round trip bit for bit; the tests compare the file bytes
    of split and one-go runs. The file is also readable when something goes wrong.
  - Robustness: the sha256 turns a truncated or edited file into a clear error instead of a
    quietly different run. The file is written to a temporary file and renamed, so a failed run
    never leaves half a checkpoint.
- **Command line library: `argparse`** (standard library).
  - Alternative considered: `click`.
  - Why argparse: it needs no extra dependency. It already gives subcommands, required options, a
    usage message and exit code 2 for a bad argument. Each range rule (`--alpha` in (0, 1] and
    so on) is a small type function, so a bad value is reported before any work starts.
- **Test tool: `pytest`.**
  - Alternative considered: `unittest`.
  - Why pytest: `parametrize` turns one test into every A + B split and every kind of damage.
    `tmp_path`, `capsys` and `monkeypatch` give each test its own files and output, and
    `monkeypatch` lets a test count `InventoryEnv.step` calls to prove a resume does not replay.
- **Dependency pinning: `requirements.txt` with exact `==` versions** for numpy and the test
  tools, including pytest's own dependencies; `pyproject.toml` records Python 3.12.
  - Alternative considered: `uv sync` with `uv.lock`.
  - Why requirements.txt: it needs only pip, which every Python has, so a stranger following the
    README needs no extra tool. The package runs from the repository root, so no `-e .` line is
    needed.
- **CI: GitHub Actions** (`.github/workflows/tests.yml`).
  - Alternative considered: a pre-push git hook on my own machine.
  - Why Actions: the repository lives on GitHub, and Actions runs on every push and pull request,
    on a clean Ubuntu machine with Python 3.12 and the pinned requirements. That is close to how
    the program is checked. A hook only runs on my machine and can be skipped. After the tests,
    the workflow also runs `train` and `evaluate` once from the repository root.

## 3. Failure behaviour

In every case below, the exit code is non-zero and standard error gets one line starting with
`shoplearn: error:`. There is no traceback and `--out` is not written.

| Failure | What the program does | Which test covers it |
|---|---|---|
| Argument missing (`--fee`, `--days`, `--seed`, `--out`, `FILE`) | argparse prints usage and names the missing argument; exit 2 | `test_train.py::test_bad_arguments_fail_cleanly`, `test_missing_out_fails_cleanly`, `test_evaluate.py::test_missing_file_argument_fails`, `test_failures.py::test_resume_still_needs_fee_and_seed` |
| Argument out of range or not a number (fee < 0, days 0, alpha 0 or 1.5, half-life 0 or nan, epsilon −0.1, `--n-seeds 1`) | Type function rejects it with the allowed range; exit 2 | `test_train.py::test_bad_arguments_fail_cleanly`, `test_compare.py::test_bad_arguments_fail_cleanly` |
| Checkpoint missing, or a directory | "checkpoint not found" / "cannot read"; exit 1 | `test_evaluate.py::test_missing_checkpoint_fails_without_traceback`, `test_failures.py::test_resume_refuses_missing_checkpoint`, `test_directory_instead_of_checkpoint` |
| Checkpoint truncated, empty or not JSON | "not valid JSON … the file may be truncated"; exit 1 | `test_failures.py::test_evaluate_refuses_damaged_checkpoint`, `test_resume_refuses_damaged_checkpoint`, `test_truncated_checkpoint_in_a_fresh_interpreter` |
| Format version not 1, or not a shoplearn file | Names the version found and the one it reads; exit 1 | same two tests (cases `version 2`, `no version`, `other format`, `json list`), `test_version_message_names_the_version` |
| Checkpoint edited (checksum mismatch, NaN) | "checksum does not match its contents"; exit 1 | same two tests (cases `edited q`, `NaN in q`) |
| Checkpoint with a valid checksum but inconsistent contents (visits that do not add up, a value on an illegal order, day past the horizon, missing field, negative fee) | Names the inconsistency; exit 1 | same two tests (the five re-signed cases) |
| Resume whose fee, seed, alpha, half-life or epsilon differs | Lists every differing flag with the saved value; exit 1 | `test_failures.py::test_mismatched_resume_is_refused`, `test_mismatch_with_out_equal_to_resume_keeps_the_file` |
| `--out` cannot be written (no such directory) | OS error message with the path; exit 1; no partial file | `test_train.py::test_unwritable_out_fails_without_traceback` |

**A failure it does not handle: being interrupted during a long `train`.** If the user presses
Ctrl-C, or the machine stops in the middle of a run, Python prints a `KeyboardInterrupt`
traceback and every day of that session is lost. The atomic write does keep the previous
checkpoint intact. Handling it would take two things:

- catching `KeyboardInterrupt` in the loop, and saving the learner as it stood after its last
  complete day (the loop's state is always consistent between days);
- an option such as `--save-every N` that writes a checkpoint every N days, so that a crash costs
  at most N days.

A test would send SIGINT to a subprocess and then check that resuming the saved file still
matches a one-go run.

## 4. AI-use declaration

- **Tool:** Claude Code (Anthropic's coding agent), run as a cloud session.
- **What it produced:**
  - all of `shoplearn/` except `learners.py`: `training.py`, `checkpoint.py`, `evaluation.py`,
    `cli.py`, `__main__.py`, `__init__.py`;
  - every file in `tests/`;
  - `.github/workflows/tests.yml`, `pyproject.toml`, `requirements.txt` and the `.gitignore`
    additions;
  - `README.md` and the first draft of this file;
  - the commit messages, the `checkpoint-resume` branch and its pull request.
- **What it only copied:** it took `bellman_backup`, `epsilon_greedy` and `q_update` from my
  Lab 07 notebook (`lab07_three_routes.ipynb`, cells 6 and 9) into `shoplearn/learners.py`
  without changes. Those functions are my own Lab 07 work. `lab08_core.py` is the supplied
  file, unchanged.
- **Where the numbers come from:** every number in `README.md` and this file was printed by
  `python -m shoplearn` on Python 3.12, with the commands shown in the README.
