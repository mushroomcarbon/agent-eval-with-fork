# Work report: forkeval, an agent eval harness built on sandbox fork (2026-11-13 to 2026-12-04)

| | |
|---|---|
| **Status** | **Partly done.** Harness built and validated; medium1 complete (62 tasks); `decisive1` complete with its top-up (127 trunks, 25 clear decisive steps, judges scored); review follow-ups done 2026-11-28 (grader check, fresh-run control, reworded judges, null simulation); `decisive2` (held-out continuations) complete 2026-12-03; paired fork/fresh test complete (no fork penalty); prior work cited |
| **Trigger** | The operator wanted a resume project that uses the platform's new `fork` (2026-11-12): an eval harness that measures where agent runs get decided |
| **Commits** | 30 in `mushroomcarbon/agent-eval-with-fork`, all pushed; `48ff58a` stage 0 … the review follow-ups; full list in §3.10 |
| **Deployed** | Nothing deployed. Runs use the dev platform as an ordinary tenant, public SDK only |
| **Customer impact** | None. Dev only. The test tenant's sandbox limit was raised 50 → 200 on dev on 2026-11-17 for these runs (still 200) |
| **Times** | UTC |
| **Prepared by** | Claude Code with the operator |

## 1. Summary

- **What it measures.** V(s_t) = P(the run succeeds | it is in state s_t) for states along real agent runs. A state
  is the conversation so far plus the whole sandbox, processes and memory included. It is estimated by forking the
  sandbox at s_t and letting k continuations finish. A real fork, not a replay, so live processes come along.
- **Validated** against a synthetic agent whose true V is known in closed form: the true value lies inside the 95%
  interval at 64 of 64 states.
- **medium1** (Haiku via `claude -p`, 62 Terminal-Bench medium tasks, one trunk each, k = 6):
  - 45 of 62 trunks passed;
  - 44% of outcome variance is left to the run (56% is which task it is);
  - about 48% of the part left to the run is settled by step 4, 77% by step 7, 88% by step 12;
  - cost 131.7M tokens, $24.31 at the CLI's list figure, 8 plan windows, run unattended.
- **Value review (2026-11-24).** The concept is known (Monte Carlo rollouts from prefixes, as in PRM labelling and
  agent tree search), and fork with memory is parity with a few vendors, not unique. The operator chose two
  directions only a fork can answer:
  1. **Decisive step found by forks vs. LLM-judge attribution.**
  2. **A second model on the first model's exact states:** does Sonnet recover a state just after Haiku's decisive
     mistake?
- **Built for that:**
  - `--bisect`, `--confirm-k`, `--swap-model`/`--swap-at`;
  - step 0 measured once per task;
  - `forkeval judge` and `forkeval decisive`.
- **First signal**, from medium1's existing data (6 failed runs with a clear decisive step):
  - 3 of the 6 were decided by the agent ending the run while forks from its last state passed 5–6/6;
  - Opus and Sonnet judges named the same step as the forks 4/6 times, Haiku 3/6;
  - where they differ, judges named where a bug was introduced and forks where it stopped being recoverable.
- **decisive1** (2026-11-24 to 26, 127 Haiku trunks on the 26 mixed tasks, 9 windows, $47.65), pooled with medium1:
  - 58 failed runs, 25 with a clear decisive step, 10 of them the turn that ended the run;
  - judges match the forks exactly: Sonnet 17/25 (68% [49, 84]), Opus 16/25, Haiku 14/25; last step 10/25, first
    failed command 7/25, chance 26%; paired against the last step, Sonnet 10 wins to 3 (sign test p = 0.09);
  - all three judges miss the same 6 cases, 3 in each direction (§3.8);
  - from Haiku's exact state just after its decisive step, Sonnet still finishes 14/66 (21%), Haiku 9/112 (8%);
    Sonnet's passes all come from the 4 states Haiku itself sometimes recovers (Sonnet 14/24 there, 0/42 elsewhere).
- **Review follow-ups** (2026-11-27/28, §3.9):
  - `gcc-compiler-optimization`'s reference solution fails 8/8 here: its 4 clear cases are out, with
    `tree-directory-parser`'s 3 refusals. On the remaining 18 (11 tasks) judges get 11–13, the last step 4, the new
    baseline "first file written" 12: judges beat the last step (Sonnet +50 points [+8, +79], task-clustered) but
    not the first-file rule (+6 [−23, +35]);
  - fresh-run control on the 7 swap tasks: Sonnet 21/42, Haiku 32/42, so the swap result says nothing about a
    stronger model; and Haiku passed 76% fresh against 54% of its step-0 forks;
  - a same-window test does not reproduce that gap: forks 12/30 vs fresh 11/29 at low load, 14/36 vs 21/36 at
    high load (pooled −10 points [−25, +5]);
  - null simulation: on gradual runs the search calls an interior step clear 5–38% of the time.
- **Paired fork/fresh test** (2026-12-02/03, §3.11): forks 77/149, fresh 66/146 started in the same blocks, +6
  points [−4, +17]; all three phases (426 runs) +1 [−8, +10]. No fork penalty; the original gap was drift.
- **decisive2** (2026-11-27 to 12-03, §3.11, 128 trunks, $42.52): db-wal-recovery out (its grader failed correct work
  for an hour on 12-01; forkeval now keeps grader output and leaves no-verdict tests unscored); 13 clear cases, 10
  checked by held-out continuations, 10 replicate; inside the run search 73% → 8%, held out 72% → 6%. Pooled with
  decisive1 (31 cases, 14 tasks): Opus 21, Sonnet 18, Haiku 15, first file written 18, last step 8; Opus vs last
  step +42 [+8, +68], vs first file +10 [−22, +48].

## 3. What we did

### 3.1 Design (2026-11-13/14, `DESIGN.md`)

| Decision | Choice | Why |
|---|---|---|
| Agent loop | Outside the sandbox; a small loop of our own (`shell`, `write_file`) | The loop must stop at every tool boundary and hand its state over as a plain value; keeps model credentials out of the guest |
| Branching | `bp = trunk.fork(1); bp.suspend()`, later `bp.fork(k)` | One platform verb; a suspended branch point can be forked again later, which enables adaptive schedules |
| Randomness | Continuations differ only through the model's sampling | Measured: userspace PRNG state is identical in every fork, the kernel's differs |
| Statistics | Jeffreys intervals per state; unbiased k/(k-1)·p(1-p); decided-by-step from the martingale variance decomposition; hierarchical bootstrap (tasks → trunks → continuations) | k is small; the plug-in variance is biased towards "decided" |
| Platform access | Public SDK only (`zillion-asb` ≥ 0.5.0); no platform internals in the repo | The claim is "built on the public API"; the repo may go public |
| Benchmark | Terminal-Bench single-container tasks | Live processes are where a memory fork matters |

### 3.2 Stage 0: pipeline and validation (`48ff58a`, 2026-11-14)

- Task format, agent loop, trunk/branch-point/continuation runner, SQLite store with JSONL transcripts, estimators, CLI.
- Synthetic `gates` agent: three gates opened correctly with probability 0.8, 0.7, 0.9. The task keeps its state only
  in the memory of a daemon started during setup, so a fork that dropped processes would fail every test.
- `results/stage0-validation-gates.txt`:
  - 16 trunks, 64 branch points, 384 continuations, 36 fresh runs;
  - true V inside the 95% interval at 64/64 states;
  - decided-by-step 34% [2, 61] and 77% [53, 96], against true values of 25% and 80%;
  - step-0 forks 42/96 and fresh runs 14/36, against a true pass rate of 50.4%.

### 3.3 Reaching the model on a subscription (`b6a1d1f`…`a8259db`, 2026-11-16)

- `--policy claude-code`:
  - each step is one fresh `claude -p` process, with the transcript as text and one JSON action as structured output;
  - system prompt replaced, tools off, empty working directory;
  - no reasoning is carried between steps. That makes it a different agent from `--policy anthropic`, and results
    name their policy.
- Plan usage is read from the CLI's `rate_limit_event` (`five_hour`, `seven_day` utilisation).
  `--max-plan-use` / `--max-week-use` stop an experiment at a set share of each window, because the subscription is
  shared with the operator's own work.
- Smoke test (`results/smoke-claude-code-haiku.txt`): 30 runs, all scored, 29 passed.
- Seen in the smoke test: the model took to running `python3 -I`, a habit from a line the CLI adds about its host.

### 3.4 Stage 1: Terminal-Bench adapter (`042a8a7`, `01dffee`, 2026-11-16)

- A task's Dockerfile is read as a base image plus steps. The steps are applied once in a sandbox and the result is
  committed as an image (`fe-<task>:<hash>`). No Docker is involved.
- 195 of 241 tasks fit. The rest are skipped with a reason: several containers, multi-stage builds, USER, heredocs,
  and so on.
- `forkeval check`: each task must fail untouched and pass after its reference solution. 84 of 100 were sound on dev
  (`results/tbench-sound-2026-11-16.txt`).
- No benchmark content is copied into the repo.

### 3.5 Making long runs affordable (`5d5c64c`…`06837a6`, 2026-11-16/17)

| Feature | What | Why |
|---|---|---|
| `--adaptive` | Snapshot every step; measure in step order; stop after the first state whose k continuations all match the trunk's outcome | Replayed on pilot1's full grid: 59 of 266 continuations (22%), skipped states mean open variance 0.010 |
| `--max-sandboxes` | Room accounting against the tenant limit; a step with no room in 2 min is recorded as not snapshotted | A suspended branch point counts as a live sandbox; a 20-step trunk holds 21 |
| `--max-states M` | At most M measured states per trunk, evenly spaced | `chess-best-move` sat near 50% for ~20 steps at 370k tokens per continuation, ~44M tokens at every step |
| Keep/resume | When a budget stops a finished trunk, its snapshots get their deadline extended (`--keep-hours`, 24) and the same command measures them later; `forkeval drop` deletes them | A budget stop used to throw away the work in flight |
| Wind-down | Nothing new starts within 5 points of the 5-hour limit or 1 point of the weekly one | First version used 5 points for both and stopped a window 13 minutes in (5 weekly points is five windows of work) |

### 3.6 medium1 (2026-11-16 to 2026-11-20, `9b74cb6`)

- 62 sound medium tasks, one Haiku trunk each, k = 6, `--adaptive`, `--max-states 6` from the third window on.
- Chained unattended across 8 plan windows (5-hour window capped at 50%, weekly at 70%).
- Results (`results/medium1-claude-code-haiku.txt`):

| Measure | Value |
|---|---|
| Trunks passed | 45 / 62 |
| Variance at step 0 | 56.1% which task, 43.9% left to the run; 26 tasks mixed at step 0 |
| Decided by step 1 / 2 / 4 / 7 / 12 / 18 | 10.7% [-19, 38] / 39.1% / 47.9% [23, 72] / 76.5% [53, 95] / 87.5% / 94.4% |
| Branch points | 840; fork call median 2.3 s (the max, 434 s, is the harness waiting on the tenant quota of 50 before it was raised) |
| Cost | 131.7M tokens, $24.31 at the CLI's list figure |

- Read critically:
  - a typical run is about 7 steps, so "77% by step 7" means the outcome is decided gradually, not early;
  - one trunk per task and k = 6 make single curves noisy;
  - the step-1 interval crosses zero;
  - no fork-against-fresh check on these tasks yet.
- Report page (private artifact): https://claude.ai/code/artifact/7db106d6-48d8-438f-a9db-1284d65de936

### 3.7 Decisive steps and the second model (2026-11-24, `2557eb9`, `a1a4bad`, `46e2315`, `ef7ed14`)

- **Decisive move:** the biggest move of V towards the outcome between neighbouring measured points. The run's own
  outcome is a point at step T + 1, so "ended the run too early" can be the decisive step. The move is **clear** when
  it is one action wide and V moves at least 0.5 across it (`src/forkeval/decisive.py`).
- **`--bisect`:** measure the first and last states, then the middle of the biggest move, until it is one action wide
  (about 2 + log2 T states, capped by `--max-states`). Every snapshot is held until then.
- **`--confirm-k 12`:** the two states either side get 12 continuations each, and the search goes on if the move shifts.
- **Step 0 measured once per task:** all trunks of a task start from the same state, so the others reuse it
  (`skipped = 6`).
- **`--swap-model M --swap-at after`:** M continues the state just after each failed run's decisive step.
  `--swap-at all` also covers step 0 and the state just before; it was dropped for cost (below).
- **`forkeval judge`:** a judge model sees a failed run with numbered steps (the ending turn included) and names the
  decisive step.
- **`forkeval decisive`:** scores judges against the forks, with baselines (last step, first failing command, chance)
  and the swap table.
- Resumable across budget stops like everything else.
- **First signal (medium1 data, 3 judges via `claude -p`):**

| | exact | within 1 step |
|---|---|---|
| Opus 5.5 judge | 4/6 | 4/6 |
| Sonnet 5.5 judge | 4/6 | 4/6 |
| Haiku 5.5 judge | 3/6 | 4/6 |
| Baseline: last step | 3/6 | |
| Baseline: first failed command | 1/6 | |
| Baseline: random step | 19% expected | |

- Example, `ode-solver-rk4`:
  - every judge blamed step 2, where a solver making ~8× the minimum function calls was written;
  - forks from the states after step 2 and step 3 passed 6/6, so the bug was still recoverable;
  - the failure was fixed by step 4, the agent ending the run without checking the solver.
- Example, `tree-directory-parser`: forks and the Opus and Sonnet judges agree on the ending turn (the generator was
  never run); the Haiku judge blamed the generator, whose state forks passed 6/6.
- **Pilot of `decisive1`** (3 tasks, 1 trunk each, with Sonnet at step 0 and both sides):
  - 3.87M tokens, $2.33;
  - all three trunks passed;
  - `puzzle-solver` shows a clear decisive good step (5/12 → 12/12 across action 2);
  - Sonnet 11/12 against Haiku 10/18 from the same start (2 tasks only);
  - the 5-hour window hit the wind-down at 47%; 8 snapshots of one trunk kept for resume.
- **Cost finding:**
  - per continuation, Sonnet ~$0.15 against Haiku ~$0.007 (list figures);
  - the full design's Sonnet part would have been ~$45–50, about 15 windows;
  - cut to `--swap-at after`, estimated $10–15 for ~20 failed runs.

### 3.8 decisive1 (2026-11-24 to 2026-11-26)

- **Run.** 3 Haiku trunks per task on the 26 tasks mixed at step 0 in medium1, plus the pilot's, `--bisect
  --max-states 12 -k 6 --swap-model claude-sonnet-5-5 --swap-k 6 --swap-at after`, chained over 7 windows.
- **Re-cut after two windows** (operator, 2026-11-25): 12 of 78 trunks done for $10.68; a Haiku continuation averaged
  $0.025 against the pilot's $0.007 and one `chess-best-move` trunk alone took 13.9M tokens (~580k per continuation
  over 20 steps). Dropped `chess-best-move` (its 21 kept snapshots deleted; two finished trunks stay), `--confirm-k`
  12 → 8 (finished trunks keep 12), 5-hour limit 50% → 80%. Afterwards a continuation averaged $0.009 and the rest
  took 5 windows.
- **Totals before the top-up:** 86 trunks, 85 scored, 20 failed, 11 with a clear decisive step; 162.6M tokens,
  $34.13; weekly window 4% → 35%.
- **Top-up** (operator, 2026-11-26): 7 trunks a task on the 10 tasks that had failed (40 trunks; winning-avg-corewars
  left out for its 18–29-step runs). 2 windows, 54.2M tokens, $13.52; weekly 37% → 49%. Yield: 8 more clear cases
  from 40 trunks (about 1 in 5, against 1 in 3 expected).
- **Totals:** 127 trunks, 126 scored, 34 failed, 19 with a clear decisive step (7 of them the ending turn); 216.8M
  tokens, $47.65 over 9 windows. Leftover kept snapshots were dropped after each run (106, then 12).
- **Judges** (Haiku, Sonnet, Opus via `claude -p`, one answer each) on the 25 clear cases of decisive1 and medium1:
  75 judgments, a few minutes.

| | exact | within 1 step | paired vs. last step (judge only / last only) |
|---|---|---|---|
| Sonnet 5.5 judge | 17/25 = 68% [49, 84] | 18/25 | 10 / 3, p = 0.09 |
| Opus 5.5 judge | 16/25 = 64% [44, 80] | 17/25 | 9 / 3, p = 0.15 |
| Haiku 5.5 judge | 14/25 = 56% [37, 74] | 18/25 | 8 / 4, p = 0.39 |
| Baseline: last step (always the ending turn) | 10/25 = 40% [23, 59] | | |
| Baseline: first failed command | 7/25 = 28% [13, 47] | | |
| Baseline: random step | 26% expected | | |

- On the 10 ending-turn cases the judges get 6–7 right; on the other 15, 8–10.
- **The 6 cases every judge misses by more than one step:**

| Run | Forks | Judges | Reading |
|---|---|---|---|
| `gcc-compiler-optimization` 96d44b (d1) | the ending turn, 7 (V 6/8 before) | 4–5, the timing script and its noisy numbers | bug went in earlier, still fixable; lost when the agent stopped |
| `gcc-compiler-optimization` 73a368 (d1) | the ending turn, 5 (V 5/8 before) | 2–3 | same pattern |
| `ode-solver-rk4` 0f8ec5 (m1) | the ending turn, 4 (V 6/6 before) | 2, the solver with ~8× the needed calls | same pattern (the earlier example) |
| `ode-solver-rk4` 5466e7 (d1) | 2, the first solver (V 7/8 → 3/8 → 1/6 at 3) | Opus/Sonnet 4 (a later rewrite), Haiku 7 (`rm -rf` of the output) | forks put the loss earlier than any judge; the mechanism is not visible in the transcript |
| `solve-sudoku` 8e4458 (d1) | 8, the template-matching script for the unread cells (V 6/8 → 2/8) | Opus/Sonnet 10 (wrote the guessed fill), Haiku 4 (accepted the OCR) | judges blame the step that commits the answer; forks show the method chosen at 8 had already lost most of it (V 6/6 at 5, after Haiku's step 4) |
| `dna-insert` 75a985 (m1) | 4 (V 6/6 → 2/6) | 7, the primer design script | medium1 states, k = 6, no confirmation; V at step 2 was also 2/6, so this one may be noise |

- **Reading.** The disagreements go both ways. Judges anchor on visible moments: where code was written with a bug, or
  where the final answer was written out. Forks measure recoverability, which can be lost later than the bug (when
  the agent stops without checking) or earlier than the visible failure (when an approach is chosen that the later
  steps cannot rescue).
- **Second model** (pooled over states; states of one task are not independent):

| State | Sonnet | Haiku |
|---|---|---|
| Step 0 (pilot tasks only) | 11/12 = 92% [67, 99] | 509/703 = 72% overall |
| Just before the decisive step | | 129/168 = 77% [70, 83] |
| Just after the decisive step | 14/66 = 21% [13, 32] | 9/112 = 8% [4, 14] |

- Per state just after the decisive step (11 decisive1 runs with a Sonnet measurement): where Haiku's continuations
  pass 0 times (7 states), Sonnet passes 0/42; where Haiku passes sometimes (ode 3/8, sudoku 2/8, gcc af6255 1/8,
  swe-bench fcb8f5 1/8), Sonnet passes 6/6, 5/6, 3/6 and 0/6. A step that is fatal for Haiku is fatal for Sonnet
  too; Sonnet's edge is on states that are damaged but not dead.
- Results: `results/decisive1-claude-code-haiku.txt`.

### 3.9 Review follow-ups (2026-11-27/28)

- **Review.** An independent Opus 5.5 reviewer read the repo, results and write-up (2026-11-27). Accepted findings:
  grader noise in the gcc ending-turn cases; the search selects the biggest move, so its continuations overstate it;
  weak baselines (first file written scores 15/25); no control for the swap; the judge question asked about an ideal
  agent; an unusual policy (`claude -p`). It also asked for prior work to be cited (OmegaPRM, Math-Shepherd, VinePPO,
  Who&When; checked and cited 2026-12-04, §3.11).
- **Built** (`39de1ae`): `forkeval grader`; `--holdout-k` (continuations at each side of a clear step recorded as
  `<policy>#holdout`, never used by the search) and `decisive --replicated`; judge `--prompt-version 2 --samples 3`
  (`introduced` and `unrecoverable`, majority vote, ties to the earlier step); the first-file-written baseline;
  task-clustered bootstrap intervals and paired differences against the last-step and first-file rules; the per-case
  ending-turn split; `--exclude`; `forkeval null` (`nullsim.py`). 62 unit tests.
- **Fresh forks at decisive1's states were not possible**: its branch points were deleted after measurement and the
  kept leftovers dropped. `decisive2` replaces that step.
- **Grader check** (`results/grader-2026-11-27.txt`): 26 tasks, reference solution applied once, forked 8×, every copy
  scored. 25 pass 8/8; `gcc-compiler-optimization` fails 8/8.
- **Ending-turn split** of the 10 ending-turn cases: in 3 a copy that also stopped at once passed (gcc 96d44b 6/8,
  gcc 73a368 4/6, ode 0f8ec5 1/1); 3 are `tree-directory-parser` refusals; 4 are agents stopping too early
  (code-from-image, fasttext, sanitize-git-repo, tree 95415a).
- **Judges re-scored** (`results/review-followups-2026-11-28.txt`; intervals resample tasks):

| | all 25 (13 tasks) | without gcc, tree: 18 (11 tasks) |
|---|---|---|
| Sonnet judge | 17 = 68% [41, 92] | 13 = 72% [45, 94] |
| Opus judge | 16 = 64% [39, 88] | 12 = 67% [44, 92] |
| Haiku judge | 14 = 56% [33, 79] | 11 = 61% [33, 84] |
| v2 "introduced", majority of 3 (Haiku / Opus / Sonnet) | 16 / 17 / 15 | 13 / 13 / 13 |
| v2 "unrecoverable" (Haiku / Opus / Sonnet) | 8 / 10 / 16 | 4 / 4 / 12 |
| first file written (else last step) | 15 = 60% [36, 84] | 12 = 67% [41, 92] |
| last step | 10 = 40% [13, 68] | 4 = 22% [5, 50] |
| first failed command (else last step) | 7 = 28% | 2 = 11% |
| random | 26% | 19% |

- Paired, on the 18: Sonnet vs last step 10/1, +50 points [+8, +79]; Opus 9/1, +44 [+12, +71]; Haiku 8/1, +39 [0, +67].
  Vs first file written: Sonnet 3/2, +6 [−23, +35]; Opus 4/4; Haiku 2/3. On all 25 no judge's difference from the
  last step excludes zero (Sonnet +28 [−10, +65]).
- Haiku and Opus answer "unrecoverable" with the last step almost every time; Sonnet does not.
- **Null simulation** (`forkeval null`, k 6, confirm 8, 12 states, 2000 runs a cell): on paths where V falls evenly
  from 0.6 or 0.8 to 0–0.4, an interior step is called clear 5–38% of the time (more for bigger total falls and
  shorter runs); with V_T ≥ 0.4 the ending turn is called clear 38–81% (correctly: the run did fail at its end). A
  single drop at action 3 of 8 is found at the right action 98% (0.9 → 0.1), 68% (0.8 → 0.2), 21% (0.7 → 0.3).
- **Fresh-run control** (`fresh1-haiku`, `fresh1-sonnet`: 6 fresh runs each on the 7 swap tasks, 2026-11-27): Haiku
  32/42, Sonnet 21/42; every failure an `end_turn` with a wrong answer. Sonnet $0.205 a run, Haiku $0.024; Sonnet
  runs are shorter (6.3 steps against 8.4) and it skips checks (polyglot-c-py: 0/6, 1–2 steps each; dna-insert:
  computes melting temperatures itself when `oligotm` is missing, then stops). The swap's 0/42 therefore says
  nothing about a stronger model.
- **Fork against fresh**, same 7 tasks: Haiku fresh 32/42 = 76%, step-0 forks 97/178 = 54%, trunks 40/77 = 52%.
  decisive2's step-0 forks, started hours after the fresh runs, pass 7/18, so not time drift. Timed-out commands are
  equally common (12% fresh, 12% step-0 forks); no DNS, connection, pip or clock errors in any transcript. Fresh runs
  take 244 s on average, continuations 356 s although most start mid-run. Candidates: the suspend/restore every
  trunk and continuation goes through, or load (continuations run many at a time on the single dev box). Open.
- **Fork against fresh, same window** (2026-11-28, `results/fork-vs-fresh-2026-12-02.txt`; script `forkfresh.py` in
  the scratchpad). Probes with no model calls on a fresh box, the same box after a fork and two forks: nproc,
  memory, cgroup limits, environment, PATH, user, clock, DNS, disk identical. Runs on dna-insert,
  adaptive-rejection-sampler, solve-sudoku:

| | fresh | fork of the step-0 branch point | fork − fresh (task-stratified) |
|---|---|---|---|
| 4 at a time, no model queue | A 11/29 = 38% | B 12/30 = 40% | +1 [−20, +22] |
| 12 at a time, 4 model slots | D 21/36 = 58% | C 14/36 = 39% (6 per branch point) | −19 [−42, +3] |

  Fresh runs on these tasks were 14/18 on 2026-11-27 and are 38–58% here; forks over all experiments 50/110. Reading:
  no fork effect at low load; under load inconclusive; between-session drift is as large as the original gap, and
  that comparison was across sessions. Paired follow-up (`forkfresh2-F`/`-R`): each block forks 6 continuations of one
  branch point and starts 6 fresh boxes at the same moment, 8 blocks a task, two blocks at a time.
- **Kept-snapshot bug** (`262b01c`). decisive2's chain stopped on 2026-12-02 with `tenant_quota_exceeded`: 227
  kept snapshots of 17 unfinished trunks. Two causes: a run resumed only the newest kept trunk of each task and ran
  new trunks in place of the others, so leftovers piled up (harmless with 24 h keeps, which expired; not with 96 h);
  and kept snapshots were not counted against `--max-sandboxes`. Fixed: every kept trunk is resumed, kept snapshots
  count from the start (`Runner.reserve`), a run that cannot fit them refuses to start; `forkeval drop --passed`
  deletes passed runs' snapshots and records their states as lost (125 deleted, 102 kept). 63 tests.
- **decisive2** (from 2026-11-27): 5 Haiku trunks a task on 23 tasks (gcc, tree and chess out), `--bisect
  --max-states 12 --confirm-k 8 --holdout-k 12`. Sonnet at step 0 and both sides (`--swap-at all`) for the first 3
  windows, dropped 2026-11-28 (control above; most of the cost). After 3 windows: 431 runs, $13.09, 3 clear cases;
  resumed 2026-12-01 after the weekly reset. First held-out numbers: just before the step, search 17/24, held
  out 14/29.

### 3.11 Paired fork/fresh test, decisive2, grader failures, prior work (2026-12-02 to 12-04)

- **Paired fork/fresh** (`forkfresh2-F`/`-R`, `results/fork-vs-fresh-2026-12-02.txt`). Each block: 6 continuations of
  one step-0 branch point and 6 fresh boxes started at the same moment; two blocks at a time (24 runs), 8 model
  slots, 8 blocks a task on dna-insert, adaptive-rejection-sampler, solve-sudoku. 2026-12-02 22:00 to 12-03 04:21,
  $12.98. 29 runs unscored, all stopped by the five-hour guard (F 13, R 16).

| task | fork | fresh |
|---|---|---|
| adaptive-rejection-sampler | 29/53 | 25/50 |
| dna-insert | 33/48 | 27/48 |
| solve-sudoku | 15/48 | 14/48 |
| total | 77/149 = 52% | 66/146 = 45% |

  Fork − fresh, mean over tasks, runs resampled within task and arm: +6 points [−4, +17]. All three phases (strata
  task × phase, weighted by runs; forks 103/215, fresh 98/211): +1 [−8, +10]. Reading: no fork penalty; a penalty
  over about 8 points is excluded. Phase 2's −19 was noise; the 76%-vs-54% gap compared sessions.
- **decisive2** (`results/decisive2-claude-code-haiku.txt`): 2026-11-27 to 12-03, 16 windows, 2399 runs, 128 trunks
  (95 passed), 228.0M tokens, $42.52; judges v1 and v2 on its clear cases 2026-12-03 (144 v2 answers).
- **Grader failure window.** The three db-wal-recovery cases (step 1, drops +0.71 to +0.83) were the only ones held
  out did not replicate, and in the wrong direction (held out before 0–4/12, after 7–9/12). Pass rates of
  db-wal-recovery by start time: 6/7 at 13:50, then 1/21, 0/30, 1/22, 0/2, 1/24 from 14:10 to 15:00, then 17/30 and
  17/19. Other tasks in the window were unaffected (adaptive-rejection-sampler 4/6, 1/6, 3/6, 2/2). 55 failed runs,
  all started 14:06–15:10, print the correct 11-record `recovered.json` (the test reads only that file); none
  outside the window does. One state: search continuations 0/8 at 14:28–14:42, held out 7/12 at 15:10–15:17. Both
  graders install curl, uv and pytest from the network with the same base image, so a plain network outage does not
  explain why only one task was hit; grader output was not stored, so the cause is unknown. The three trunks
  themselves were graded inside the window. db-wal-recovery is left out (`--exclude`).
- **Built**: `score()` saves the last 8000 bytes of the test output as `transcripts/<run>.grade.txt`;
  `pytest_verdict()` returns None when pytest reached no verdict (no summary or no test in it); such a run is graded
  once more after 30 s and otherwise recorded unscored with `error` `grader: ...` instead of as a failure. A timed-out
  test still counts as a failure (the agent's program may hang). `decisive --exclude` now also applies to the pooled
  per-model section. 64 tests.
- **Held out, without db-wal** (13 clear cases, 9 tasks; 4 ending-turn): 10 measured on both sides, 10 replicate; 3
  adaptive-rejection-sampler cases lost their 'after' snapshot in the sandbox-limit fix. Inside the run (6 cases):
  search 35/48 → 4/48, held out 52/72 → 4/72. Ending turn (4): held out before 43/48. So on these runs the search's
  selection did not inflate the drop measurably; the null simulation's false-positive rate concerns gradual runs,
  and none of the 10 looked gradual to held-out continuations.

| decisive2, 13 cases (9 tasks) | exact | on the 10 replicated |
|---|---|---|
| Opus judge | 9 = 69% [46, 91] | 7 |
| Sonnet judge | 5 = 38% [10, 69] | 4 |
| Haiku judge | 4 = 31% [0, 60] | 3 |
| v2 introduced (Haiku / Opus / Sonnet) | 7 / 8 / 5 | 4 / 5 / 4 |
| first file written | 6 = 46% [14, 75] | 4 |
| last step | 4 = 31% [0, 67] | 4 |
| random | 13% | 14% |

| pooled: decisive1 + medium1 + decisive2 (gcc, tree, db-wal out), 31 cases, 14 tasks | exact |
|---|---|
| Opus judge | 21 = 68% [46, 88] |
| Sonnet judge | 18 = 58% [33, 77] |
| Haiku judge | 15 = 48% [26, 69] |
| v2 introduced (Haiku / Opus / Sonnet) | 20 / 21 / 18 |
| first file written | 18 = 58% [32, 79] |
| last step | 8 = 26% [9, 54] |
| first failed command | 4 = 13% |
| random | 16% |

  Paired: Opus vs last step 15/2, +42 [+8, +68]; vs first file 9/6, +10 [−22, +48]. Sonnet vs last step +32 [−10,
  +61], vs first file 0. Judge ranking flips between decisive1 (Sonnet first) and decisive2 (Opus first); stable:
  judges ≫ last step, ≈ first file written.
- **Prior work** (checked 2026-12-04):
  - Math-Shepherd (Wang et al., ACL 2024, arXiv:2312.08935): per-step labels for math solutions from Monte Carlo
    completions, to train a PRM without human labels.
  - OmegaPRM (Luo et al., 2024, arXiv:2406.06592): MCTS plus binary search for the first wrong step in a chain of
    thought; 1.5M labels. Same search idea as `--bisect`.
  - VinePPO (Kazemnejad et al., ICML 2025, arXiv:2410.01679): Monte Carlo value estimates from intermediate states
    replace PPO's value network. All three resample from a text prefix; forkeval's addition is an exact restart of
    an environment state (VM with memory), on realistic tasks.
  - Who&When (Zhang et al., ICML 2025, arXiv:2505.00212): failure attribution in multi-agent systems against human
    labels (184 failures); step-level accuracy of LLM judges low. Our ground truth is counterfactual, not annotated.
  - Naagarajan and Streif (2026, arXiv:2610.16661): positional rules (always last / first step) explain much of
    attribution accuracy; report gain over the best structural baseline. Supports our first-file / last-step rules.
  - ReplayRCA (Canale and Soulis, 2026, arXiv:2610.41025): diagnoses scored by restoring the environment before a
    step and replaying a fix, in a deterministic generated environment (OpsWorld). Closest in spirit; differs in the
    environment (real, nondeterministic tasks needing a VM fork) and in measuring V along the run.
  - ProVer (Jung et al., 2026, arXiv:2609.36178): a judge proposes pivotal segments, boundary rollouts verify them,
    for GRPO credit assignment. Our judge-vs-fork numbers are a measure of how often such a proposal is right.

### 3.12 Commits

`48ff58a` stage 0 · `1e12f75` design · `b6a1d1f` claude-code policy · `bb86b1b` smoke test · `f1bed72` README ·
`042a8a7` Terminal-Bench adapter · `94c06f7` top-up runs · `1b7dccd` list-price cost · `a8259db` plan guard · `e5b071e`
README · `d1bfd71` variance split, pilot1 · `01dffee` soundness results · `5d5c64c` adaptive · `fb31ad4` weekly guard ·
`c5116fe` sandbox limit · `7fc6900` summary tidy · `0fe3945` max-states, keep/resume · `06837a6` per-window wind-down ·
`9b74cb6` medium1 results · `2557eb9` decisive steps, swap, judge · `a1a4bad` shared step 0 · `46e2315` README ·
`ef7ed14` `--swap-at` · `a3f3d6f` work log · `3602cdc` decisive1 results (interim) · `e8bf07c` decisive1 with the top-up ·
`39de1ae` review follow-ups (grader, holdout, judge v2, baselines, clustered intervals, null simulation) · the re-scored
results (`e282f8e`) · `262b01c` kept-snapshot accounting · `d15ccf7` fork-against-fresh write-up · grader output and no-verdict handling, decisive2
and paired-test results, prior work (2026-12-04).

Platform "files" (CLAUDE.md's six): not applicable. This is a separate repo that only consumes the public SDK; no API
surface changed.

## 4. Verification

| Check | Result |
|---|---|
| Unit tests (`pytest`, fakes; no platform or model) | 64 passed |
| Synthetic validation on real forks | true V inside the 95% interval at 64/64 states |
| Real model, real platform | smoke test 30/30 scored; medium1 62/62 tasks complete |
| Keep/resume across windows | exercised in medium1's chain (8 windows); snapshots survived about 2 days |
| Bisect + swap on the platform | `decisive1` pilot: 3 trunks, Haiku and Sonnet continuations scored, 0 unscored |
| Judge | 75 judgments (3 judges × 25 clear runs of decisive1 and medium1), all parsed |
| decisive1 on the platform | 127 trunks over 9 windows, 126 scored; resume across windows, the re-cut mid-run and the top-up worked |
| Grader check | 26 tasks × 8 copies scored; 25 deterministic passes, gcc 0/8 |
| Judge v2 | 225 answers (3 models × 3 samples × 25 runs), all parsed |
| Holdout on the platform | decisive2: 294 held-out continuations at 13 of 16 clear cases, 1 stopped by the plan guard, none errored |
| Paired fork/fresh | 295 runs scored, 29 stopped by the plan guard, none errored |
| Grader-failure handling | unit test: a test with no pytest verdict is run twice, logged, left unscored; not yet seen live |

## 5. Status (2026-12-04)

- Written up: decisive1, the review follow-ups, the fork-against-fresh tests (paired test included), decisive2,
  prior work; README, results files, this entry, BLOG.md and the report page updated.
- Nothing running. Weekly plan use 39% after the runs.
- The dev test tenant's sandbox limit is still 200.

## 6. Still to do

1. More clear cases (31 rank judges against the last step, not against each other); any new run now keeps grader
   output, so a grader window like db-wal's would show.
2. **Operator:** roll the dev tenant limit back to the default once the runs end.
3. **Operator:** publish the SDK release with `fork` (Python 0.5.0 / TypeScript 0.6.0) and decide whether the repo goes
   public. Until then nobody else can run it.
4. A run through `--policy anthropic` once an API key is available, so the results speak about a standard agent loop.
5. Parked (operator, 2026-11-25): training a small process reward model on fork labels, with forks run through a
   cheaper API (DeepSeek, estimated $100–250 for ~10k labelled states).

## 7. Operating it

- Launchers and the chain script live in the session scratchpad (`decisive1.sh`/`decisive2.sh TRUNKS [TASKS]`, `chain_d1.sh`, `chain_d2.sh`).
  They set the platform address and read the test tenant's token from its credential file under `/etc`. No token is
  stored in the repo.
- Progress: `forkeval summary --experiment E`, `forkeval decisive --experiment E`.
- Stop: kill the chain, then `forkeval drop --experiment E` deletes kept snapshots.
