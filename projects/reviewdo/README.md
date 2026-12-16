# reviewdo: the custom model for the reviewdo review tool

Code that is specific to training and measuring the model reviewdo runs in its per-function pass. Owned by the reviewdo session (`~/code/reviewdo`); the couch session owns everything else in this repository.

Started 2026-12-15, after an end-to-end speed test with Maris Piper v0.2 showed a gap between what reviewdo expects of the model and what `public_bugs` trains it to do. Maris Piper stays the published model built by `public_bugs`; this folder is free to choose a different prompt format, answer format and training target.

## Rules

- **Stay in this folder.** Import from `projects/pr_reviews`, `projects/public_bugs` and `finetune/`, but do not edit them: Maris Piper is built on them. If a change there is unavoidable, add an optional parameter that leaves existing behaviour alone, and check `uv run pytest projects/public_bugs finetune` still passes. `pr_reviews` has no tests of its own, so that run is the only safety net.
- **This repository is public.** No work code, pull request names, review findings, rows, traces, adapters or merged weights in it. Data stays under `~/training-data`, run outputs under `~/training-runs`. The code holds paths only.
- **Work clones are read-only.** `~/code/remundo` is read with `git show` and nothing else; no fetch, no edits.
- **The working tree is shared with the couch session.** Commit only files in this folder, by path. Never `git add -A`. Pushing is the user's action.
- **The graphics card is shared.** Run `ollama ps` before a run and start only when nothing is loaded. Never stop another tool's process; ask the user. Long runs need the user's go.
- **Train must equal serve.** Whatever prompt and settings reviewdo sends at review time must be exactly what the training rows contain.

## What already exists

Run everything from the repository root with `uv run`, as modules (`uv run python -m projects.pr_reviews.dataset ...`).

### `finetune/`: the trainer

| file | what it does |
|---|---|
| `sft.py` | LoRA fine-tuning of `Qwen/Qwen3.8-27B` in 4 bits on `{prompt, answer}` rows; loss on the answer tokens only. `--keep-epochs` saves the adapter after every epoch, `--layers` limits the blocks trained. |
| `lora.py` | the hand-written LoRA layers; save, load, merge. |
| `peft_export.py` | writes a standard PEFT adapter (`adapter_config.json`, `adapter_model.safetensors`). |
| `verdict.py` | reads the probability of `break` at the `Verdict:` line of an answer. |
| `sampling.py`, `ollama.py` | sampling several answers; asking a local Ollama model. |
| `head.py`, `dpo.py` | experiments (a trained decision head, preference training). Not used by any released model. |

`serve/adapter_server.py` serves an adapter behind an Ollama-shaped endpoint without a merge. Slower than a merged tag; useful for a quick look.

### `projects/pr_reviews/`: work review data to training rows

| file | what it does |
|---|---|
| `dataset.py` | joins review findings to the pull request export, finds the enclosing function at the reviewed commit with tree-sitter (C#, TypeScript, Svelte), renders it, splits by pull request and time. |
| `context.py` | adds the commit's diff of the file to the prompt; builds real and clean examples. |
| `generator.py` | the prompt frame, and clean functions sampled from reviewed pull requests. |
| `traces.py` | the answer format (a short trace, `Verdict: break` or `Verdict: no break`, then the finding), teacher packets and assembly of written traces. |
| `generate_eval.py` | generates answers from base or adapter and reads the verdict (`--mode verdict --samples N --force-verdict`). |
| `judge.py` | whether a generated finding matches the known one. |

Its README lists where the work data and the golden findings live.

### `projects/public_bugs/`: Maris Piper

The same row and answer format, built from open-source bug fixes. `recall.py` scores whether the known defect is named in the first answer or one of the first three; `context.py` adds definitions the function uses. Read its README before reusing the test set: it explains which rows are scored and why.

## Current model

Maris Piper v0.2: rank 16, alpha 32, trained on 1,627 public examples and 464 from the work reviews. Ollama tag `maris-piper:v0.2`, local only. Trained prompt format, thinking off, 400 output tokens.

From adapter to Ollama tag: `finetune/peft_export.py`, then llama.cpp `convert_lora_to_gguf.py --base <base snapshot>`, `llama-export-lora` onto the 16-bit base GGUF, `llama-quantize Q4_K_M`, `ollama create` from a Modelfile. Ollama refuses adapters directly, so the merge is required.

## Files

| file | what it is |
|---|---|
| `handover-models-setup.md` | every model call reviewdo makes: what it takes, what it returns, its settings, and what one model would need to do to cover them all. |
| `handover-chain-units.md` | spec from the couch session for the reviewdo session: cut a pull request into chains of logic that run from seam to seam, and three measurements on the bench that decide whether one call per chain can replace the whole pass and the verify loop. |
| `handover-dataset-layout.md` | note from the couch session on the raw, labelled and per-model-rows layout: the reader labels that are keyed by row position and need a home at the finding level, and three things that break in the couch code when a new review stage is added. |
| `reads.py` | turns the reader verdicts under `pr-reviews-review/` into records keyed by finding, and appends them to a `<number>.reads.jsonl` file beside each labelled pull request: a reader's verdict on a reviewer finding, a defect a reader found on a function sampled as clean, and a model finding a reader confirmed or refuted. Locates unnumbered functions in the file at the reviewed commit. Prints a dry run by default; `--write` appends, and a rerun adds nothing. |
| `scorer_rows.py` | builds rows for a finding scorer (function, diff and one finding in; `valid` or `invalid` out) from the reader verdicts that already exist under `pr-reviews-review/`: every model finding a reader judged real or not a bug, plus reviewer findings a reader confirmed from the shown code. Reuses the verifier system prompt from `pr_reviews/dataset.py`, so `pr_reviews/verifier_eval.py` scores it. Held out: every bench pull request and a quarter of the repositories; reviewer-written findings are never in the held-out part. Writes `~/training-data/code/reviewdo-scorer/`. |
