# Spike: does splitting a clip across Modal containers produce seams? — BLOCKED

**Status: BLOCKED before any GPU run.** Spend: **$0.00** (Modal `Metered Cost`
unchanged at `1.18` / `Billed Cost: $0.00` before and after — only `curl`/HTTP
investigation was done, zero Modal containers were started for this spike).

## The question this was supposed to answer

Does rendering a clip across ~10 separate Modal containers (no shared state
between them) produce visible flicker/seams at chunk boundaries, given that
CatV2TON's actual mechanism for temporal consistency is **overlapping
clip-based inference with Adaptive Clip Normalization (ACN)** — a mechanism
that exists specifically to blend across clip windows *within one inference
run*? Cutting that continuity at a container boundary is exactly the kind of
thing that could defeat it.

## Why this could not be tested

**The ACN / overlapping-clip pipeline code does not exist anywhere accessible
to vendor or run.**

1. `github.com/Zheng-Chong/CatV2TON` still 404s today (re-confirmed via both
   the web UI and `api.github.com/repos/Zheng-Chong/CatV2TON` → `404 Not
   Found`), same finding as `docs/2026-12-17-catvton-modal.md`.
2. The HuggingFace **weights** repo `zhengchong/CatV2TON` ships only
   `safetensors` tensors (`attention/model.safetensors`,
   `posenet/model.safetensors` at two resolution/token configs) plus a
   `config.json` and `README.md` — no Python, no pipeline, no ACN
   implementation. Confirmed via the HF API file listing.
3. One community Gradio Space, `Sheze69/universal-tryon-catv2ton`, *does*
   call a real-looking API — `V2TONPipeline.video_try_on(..., slice_frames=24,
   pre_frames=8, use_adacn=True)` — which is the actual overlapping-clip/ACN
   signature from the paper. But its `app.py` gets that pipeline by running,
   at container-build time, `git clone` against the exact same
   `Zheng-Chong/CatV2TON` GitHub URL that 404s right now. That Space's build
   cannot succeed against a fresh build today, and even if a stale running
   instance still works, its source is a third party's unverified fork, not
   something to vendor sight-unseen into this project.
4. The one other file that Space publishes,
   `universal-tryon-final-audited.zip`, is **not** the pipeline code — it
   unzips to an unrelated "audit" bundle (a FastAPI `backend/main.py` that
   proxies to the Space via `gradio_client` using an `HF_TOKEN`, an
   `.env.example`, compiled `__pycache__` files, and an `AUDIT.md`). This
   was inspected read-only and discarded; nothing from it was run or
   trusted — bundling a backend + `.env.example` + stale `.pyc` files inside
   a model-weights Space is exactly the shape of a supply-chain risk this
   project's policies tell us to avoid, independent of the dead-link
   problem.

So there is no copy of CatV2TON's actual temporal-consistency mechanism
(overlapping clips + ACN) anywhere this spike could legitimately run it —
not official, not a usable unofficial mirror.

## Why the obvious fallback would give a false answer, not a real one

`bench/benchmark.py`'s existing video path (`_run_video`) already works
around the missing CatV2TON code by running the **still** CatVTON pipeline
independently per frame, in a loop, with no cross-frame state at all — its
own docstring says so explicitly ("We don't vendor that pipeline code here
sight-unseen; this measures the achievable floor by running the still
pipeline per-frame").

Running *that* fallback split across 3–4 containers and diffing boundary
frames would not test the thing this spike needs to know. If every frame is
already independent within a single container (no overlap, no shared latent,
no ACN blending), then splitting the frame list across container boundaries
changes **nothing architecturally** — the within-chunk and boundary deltas
would be statistically identical by construction, because there was never
any cross-frame continuity to lose in the first place. Reporting that as
"no seams, chunking is safe" would be a confident-sounding false negative:
it answers "does cutting a loop of independent per-frame calls at an
arbitrary index change anything" (no, trivially), not "does cutting CatV2TON's
real overlapping-clip/ACN mechanism at a container boundary change anything"
(unknown — the one thing this spike was asked to find out).

Reimplementing the overlapping-clip + ACN algorithm from the paper
description, well enough to trust its boundary behavior, is a multi-day
engineering effort, not a cheap spike — and the task's own instructions say
to stop rather than burn budget fighting a structural block like this.

## What this does *not* rule out

This is a blocked test, not a negative result on chunking itself. It is
still entirely possible that:
- Parallel chunking across containers is fine, if each container is given a
  few frames of look-back/look-ahead overlap matching CatV2TON's own
  `pre_frames` design and the overlap is cross-faded (exactly the
  mitigation this task would have tried next).
- Parallel chunking is not fine, if ACN's normalization statistics are
  computed per-container and drift between containers with no shared state
  to reconcile them.

Both are plausible; neither is measured. Do not read "BLOCKED" as "safe to
ship" or "unsafe to ship" — it is "not yet knowable without either (a) the
real CatV2TON pipeline code running somewhere, or (b) a from-scratch
reimplementation of overlapping-clip ACN, neither of which fits this spike's
budget or scope."

## Recommendation

Before building the 10-container chunking architecture on the assumption
that it's safe:
1. Get an authoritative, runnable copy of CatV2TON's `modules/pipeline.py`
   (overlapping-clip + ACN) — e.g. contact the paper authors, check if the
   GitHub repo is temporarily down vs. permanently removed, or check
   alternate mirrors/forks with a provenance you're willing to trust and
   audit line-by-line (not the one found here).
2. Only then run this exact spike for real: one 3-second clip as a single
   container (ground truth), the same clip split 3–4 ways across separate
   containers with the real ACN pipeline, concatenated, and a measured
   frame-to-frame MAD at boundaries vs. within chunks.
3. If that is not available in reasonable time, treat "render on one
   container, accept 4+ minutes" as the only validated fallback for video,
   and treat 10-way parallel chunking as an unproven, higher-risk
   optimization — not the default plan.

## Cost accounting

- `modal billing summary` before: `Metered Cost: 1.18` / `Billed Cost: $0.00`
  (pre-existing balance from earlier, already-reported benchmark tasks; see
  `docs/2026-12-17-catvton-modal.md`).
- `modal billing summary` after: unchanged — `Metered Cost: 1.18` /
  `Billed Cost: $0.00`.
- **This spike's spend: $0.00.** No Modal function was called; the
  blocker was found during the pre-flight research (checking GitHub/HF/Space
  file listings over plain HTTP) before any container would have been
  started, exactly per the task's "do not burn budget fighting it"
  instruction.
