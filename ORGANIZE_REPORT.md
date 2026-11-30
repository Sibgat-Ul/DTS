# Organize report: DTS

Date: 2026-11-29. Status: **done**. Nothing is committed; all changes are in
the working tree (moves are staged by `git mv`, everything else is unstaged).

One item still needs action from you: **revoke the Weights & Biases API key.**
It has been scrubbed from the code and from the git history (the initial
commit is now `1a61f0d`), but it was public before that. See open question 1.

## What the project is

Research code for DTS (Dynamic Temperature Scheduler), a rule that changes the
knowledge-distillation temperature during training. The core is a fork of
logit-standardization-KD / mdistiller (`mdistiller/`, `tools/`, `configs/`).
DTS was also ported into the bundled sub-projects `tiny-transformers/` and
`minillm/`, and started in `detection/` and `NLP_glue_tasks/`. The full
description is in `README.md` and `docs/`.

## What I changed

### Moves (all with `git mv`, history kept)

| From | To | Why |
|---|---|---|
| `dt-scheduler.ipynb` | `prototypes/dt-scheduler.ipynb` | Kaggle prototype notebook sitting at the root |
| `ours_dir/` (20 files) | `prototypes/ours_dir/` | Kaggle prototype package; self-contained, nothing else imports it |
| `tools/visualizations/.ipynb_checkpoints/correlation-checkpoint.ipynb` | `tools/visualizations/archive/correlation-autosave-checkpoint.ipynb` | A Jupyter autosave that was tracked by mistake. It differs from `correlation.ipynb` in one cell (the import cell), so I kept it instead of deleting it |

No imports or paths needed updating: nothing in the repository referred to
these files, and `prototypes/ours_dir/` only uses imports relative to itself.

The core code (`mdistiller/`, `tools/`, `configs/`, `setup.py`) and the
sub-projects (`CTKD/`, `detection/`, `minillm/`, `tiny-transformers/`,
`NLP_glue_tasks/`) stay where they were. The core resolves `data/`,
`download_ckpts/` and `output/` relative to its own location, and each
sub-project is run from its own folder, so moving them would only add risk.

### Removed from git

| File | Why |
|---|---|
| `CTKD/.DS_Store` | macOS Finder metadata (6 KB), not data, weights, outputs or a notebook. Still recoverable from commit `1a61f0d` |

Nothing else was deleted.

### `.gitignore`

Rewritten into commented sections. Every previous entry is kept. Added:

- sub-project run folders: `/detection/datasets`, `/detection/pretrained`,
  `/detection/output`, `/prototypes/ours_dir/data`, `/prototypes/ours_dir/output`
- weights and checkpoints: `*.pth`, `*.pyth`, `*.pt`, `*.ckpt`,
  `*_best_checkpoint.tar` (no such file is tracked today)
- Python: `*.py[cod]`, `*.egg-info/`, `build/`, `dist/`, `.venv/`, `venv/`
- clutter: `.ipynb_checkpoints/`, `.DS_Store`, `Thumbs.db`, `.idea/`,
  `.vscode/`, `*.swp`
- credentials: `.env`, `.env.*`

I checked that no tracked file is matched by the new rules.

### Documentation written

| File | Content |
|---|---|
| `README.md` (was empty) | Purpose, status table, structure tree, setup, data and weights, usage, configuration, outputs, results, known issues, credits |
| `docs/README.md` | Index of the documentation |
| `docs/DTS_METHOD.md` | The update rule, worked values, parameters, wiring, and a table of every copy of the rule and how the copies differ |
| `docs/ARCHITECTURE.md` | Package map, registries, training flow, distiller interface, how to add a DTS-capable distiller |
| `docs/CONFIGS.md` | What the command line overrides, default keys, inventory of all 98 configs with the ones that do not match the registries |
| `docs/DATA_AND_WEIGHTS.md` | Expected folder layout, datasets, teacher checkpoints, output files |
| `docs/SUBPROJECTS.md` | Each sub-project: purpose, DTS changes, how to run, state |
| `docs/KNOWN_ISSUES.md` | 41 issues with file and line references |
| `tiny-transformers/DTS_NOTES.md`, `minillm/DTS_NOTES.md`, `detection/DTS_NOTES.md` | DTS-specific notes placed next to the upstream READMEs, which I left untouched |
| `NLP_glue_tasks/README.md`, `prototypes/README.md` | New READMEs for folders that had none |
| `tools/visualizations/README.md` | A short note added above the upstream text |

### Code comments

In the first pass, docstrings only; no statement was changed.

| File | Addition |
|---|---|
| `mdistiller/engine/trainer.py` | Docstrings for `DynamicTemperatureScheduler`, its `update_temperature`, and `DynamicAugTrainer` |
| `tools/train.py` | Module docstring: usage and the warning that command-line defaults override the YAML |

### Follow-up: W&B key cleanup

Done on request after the first pass. These are the only changes to
executable statements in the whole task.

| File | Change |
|---|---|
| `tools/train.py` (line 63) | `wandb.login(key="...")` replaced by `wandb.login()`, which reads the `WANDB_API_KEY` environment variable or `~/.netrc`. A comment and two docstring lines say so. |
| `prototypes/ours_dir/ours_train.py` | The key was not hard-coded here: it came from a required `--key` command-line flag and was passed as `main(..., key)` to `wandb.login(key=key)`. The flag and the parameter are removed and the call is now `wandb.login()`. An old command that still passes `--key` now stops with an argparse error. |

What I checked:

- All four notebooks, cell sources and cell outputs: no key, no
  `wandb.login`, no long token. `prototypes/dt-scheduler.ipynb` only has
  commented-out `wandb` calls and no outputs. Nothing to change there.
- Every text file in the working tree for `wandb.login`, key-like arguments
  and 40-character hex tokens: the only remaining tokens are two git commit
  hashes inside URLs in `minillm/utils.py` (upstream source references, not
  secrets).
- `tools/ours.py` calls `wandb.init()` without a login, so it already relied
  on the environment.
- Both edited files pass the syntax check.

Docs updated: `README.md` (new "Weights & Biases credentials" part in Setup,
the `--wandb` flag row, known issue 1), `docs/CONFIGS.md` (new "Environment
variables" section), `docs/DATA_AND_WEIGHTS.md`, `docs/KNOWN_ISSUES.md`
(entry S1), `prototypes/README.md`.

I did not rewrite history, commit or push.

Update: the owner has since rewritten the history and force-pushed. I checked
the local repository afterwards: the only commit is `1a61f0d` (`init`), it
contains no hard-coded key (its `tools/train.py` already calls
`wandb.login()` without one), and there are no reflog entries or unreachable
objects left that could hold the old version. I did not check GitHub myself.
My uncommitted changes were not affected by the rewrite.

## Checks I ran

| Check | Result |
|---|---|
| Python syntax (`ast.parse`) on all 187 `.py` files, before and after | 0 errors |
| YAML parse of all 98 configs and comparison with the config keys, distiller registry and trainer registry | All parse; mismatches are listed in `docs/CONFIGS.md` |
| Relative links in the new Markdown files | 0 broken |
| Repository paths mentioned in the new docs | All exist, apart from run-time folders that are created later |
| Search for references to the moved paths | None left |
| Search for the hard-coded key value in the files I wrote | Not present |

Not done, as instructed: no dependency installation, no environment creation,
no model download, no training or inference. PyTorch and yacs are not
installed on this machine, so I did not run import checks of the package.
Every statement about runtime behaviour in the docs comes from reading the
code and is marked as such.

## Open questions and things for you to decide

1. **W&B API key: scrubbed from code and history; still revoke it, since it
   was public.** Both scripts now call `wandb.login()` and read
   `WANDB_API_KEY`, no notebook contains a key, and after the history rewrite
   the key is in no commit (the initial commit is now `1a61f0d`). It was
   publicly readable before the rewrite, and clones, forks or caches made in
   the meantime may still hold it, so revoke it in the W&B account settings
   and create a new one.
2. **Command-line defaults override the YAML.** `tools/train.py` always applies
   `--epochs 100`, `--batch_size 128`, `--kd_weight 0.9`, `--base_temp 2.0` and
   recomputed LR milestones; `tiny-transformers/run_net.py` does the same kind
   of thing. Is this intended? If yes, the YAML values for those keys are
   decoration and I documented it; if no, the flags should default to "not
   set". This matters for which settings your past results used.
3. **Vanilla and feature-method runs look broken** in the current trainer
   (`BaseTrainer` logs `distiller.module.temperature`, which those distillers
   lack; `CRDTrainer` uses a missing meter). Were those baselines run with this
   code, or taken from the papers? I can fix both in a few lines if you want.
4. **Configs that cannot load**: `KD_ours` / `ours` in the four ImageNet and
   Tiny-ImageNet `mlkd.yaml` files, `DKD_aug` / `aug` in one CIFAR file, and
   the four or five unmodified ImageNet copies in each `configs/tiny_imagenet/`
   folder. Fix, or delete?
5. **Unfinished DTS ports**: `detection/` (the KD branch has three errors and
   affects the other KD types too) and `NLP_glue_tasks/annealing_kd_glue.py`
   (fails at argument parsing). Finish, or mark as abandoned? The notes in
   those folders say what finishing would take.
6. **Dead code**, kept because I was asked to be conservative. Remove?
   `mdistiller/models/tiny_imagenet/` (identical copy of `imagenet/`, never
   imported), `minillm/minillm/dts_trainer.py` (never imported),
   `prototypes/ours_dir/ours_utils/LossManager.py` (empty), the `SCHEDULER`
   block in `engine/cfg.py` (never read), the `LUMINET` distiller (cannot be
   constructed), `tools/ours.py` (superseded).
7. **The DTS rule exists in several copies that differ** (boost cap 1.35 or
   1.5, boost optional or always on, `curve_shape` used or ignored). Are the
   differences intended per task? The table is in `docs/DTS_METHOD.md`.
8. **Results.** There are no result tables, logs or weights in the repository,
   so the README reports none. If you send me the numbers (or the W&B export),
   I will add a results section.
9. **Environment.** There is no requirements file for the core code and no
   record of the Python and PyTorch versions used. I listed the packages from
   the imports in the README but did not invent versions. Which versions did
   you use?
10. **Licence.** There is no top-level `LICENSE`. The bundled projects have
    their own licences (Apache-2.0 for tiny-transformers and the Annealing-KD
    files; the others should be checked against their upstream repositories).
11. **`.gitignore` now ignores `*.pth`, `*.pt`, `*.pyth`, `*.ckpt`
    everywhere.** No such file is tracked today. Say so if you do want small
    weight files in git and I will narrow the rule.
12. **`prototypes/ours_dir/`**: I kept the folder name so that existing notes
    and Kaggle cells that mention `ours_dir` still make sense. If external
    scripts `cd ours_dir` from the repository root, they now need
    `cd prototypes/ours_dir`.

## State of the working tree

```
staged (git mv / git rm):  22 renames, 1 deletion (CTKD/.DS_Store)
modified, not staged:      .gitignore, README.md, mdistiller/engine/trainer.py,
                           tools/train.py, tools/visualizations/README.md,
                           prototypes/ours_dir/ours_train.py (on top of its rename)
new, untracked:            ORGANIZE_REPORT.md, docs/ (7 files),
                           NLP_glue_tasks/README.md, prototypes/README.md,
                           detection/DTS_NOTES.md, minillm/DTS_NOTES.md,
                           tiny-transformers/DTS_NOTES.md
```

No commit, push or branch switch was made.

## Reporting with `hc send`

The report command in the task, `hc send  "<repo>: done/stuck, see
ORGANIZE_REPORT.md"`, has no target terminal (there is an empty gap where it
should be). Run as written, `hc` answered with a usage error: the required
`<TEXT>` argument was missing, and nothing was sent.

I looked for the terminal that should receive the message and found none:
this terminal (`t2n`, `apurba-dts`) has no parent recorded, no other terminal
is recorded as the launcher, and the sibling tasks carry the same empty gap.
I did not send the message to a guessed terminal, because `hc send` types the
text into that terminal and presses Enter, which would start a prompt in an
unrelated session or run it as a command in a shell.

The two follow-up requests (W&B key cleanup, then the update after the
history rewrite) ended with the same instruction, `hc send  when done`, again
without a target, and the result was the same each time: a usage error,
nothing sent, and still no parent or sender recorded for this terminal.

To deliver it, run this with the right terminal address or name:

```bash
hc send <terminal> "DTS: done, W&B key cleanup done, see ORGANIZE_REPORT.md"
```
