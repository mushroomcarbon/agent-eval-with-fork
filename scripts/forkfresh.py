"""Fork against fresh, same window, Haiku via claude -p (2026-11-28).

Phase 1, low load (4 runs at a time, 4 model slots: no queue):
  A  fresh: a new box, prepared, run.
  B  fork of the start: a new box, prepared, forked once and the copy suspended (a branch point, as in a trunk),
     then forked once more and the run continues on that copy (a continuation from step 0).
Phase 2, high load (12 runs at a time, 4 model slots: queued, as the experiments ran):
  C  six continuations at once from one step-0 branch point.
  D  six fresh boxes at once.
Phase 3, paired blocks (forkfresh2, 2026-12-02): each block starts six continuations of one step-0 branch point
  (F) and six fresh boxes (R) at the same moment, so both see the same load and the same model window; two blocks
  at a time (24 runs), 8 model slots.
Results: results/fork-vs-fresh-2026-12-02.txt. Needs SANDBOX_OSS_TOKEN, the `claude` CLI logged in, and a
Terminal-Bench checkout (TBENCH_TASKS, default ../terminal-bench/original-tasks). Run from the repo root.

Usage: python scripts/forkfresh.py PHASE(1|2|3) ROUNDS TASK...
"""
import asyncio, os, random, sys, time
from pathlib import Path
from forkeval.env import SandboxFactory
from forkeval.runner import Runner, Budget, prepare, finish
from forkeval.policy import ClaudeCodePolicy, BudgetExceeded, GatesPolicy
from forkeval.store import Store
from forkeval.tbench import load_tbench_task

ROOT = Path(os.environ.get("TBENCH_TASKS", "../terminal-bench/original-tasks"))
store = Store(Path("data"))
factory = SandboxFactory()
helper = Runner(factory=factory, policy=GatesPolicy([]), store=store, experiment="forkfresh1", concurrency=1)
policy = ClaudeCodePolicy("claude-haiku-5-5", concurrency=4, max_plan_use=0.8, max_week_use=0.95)

async def new_box(task):
    box = await factory.create(image=await helper.image_for(task), flavor=task.flavor, ttl=task.ttl,
                               tags={"forkeval": "forkfresh1"})
    try:
        await prepare(box, task)
    except BaseException:
        await box.delete(); raise
    return box

async def drive(arm, task, box):
    exp = f"forkfresh1-{arm}" if arm in "ABCD" else f"forkfresh2-{arm}"
    run_id = store.start_run(experiment=exp, task_id=task.id, policy=policy.name, kind="fresh", sandbox_id=box.id)
    try:
        await finish([{"role": "user", "content": task.instruction}], box, policy, task, store, run_id,
                     Budget(store, exp, None))
    finally:
        await box.delete()

async def branch_point(task):
    """A prepared box, forked once; the copy is suspended (the step-0 branch point); the source is deleted."""
    src = await new_box(task)
    try:
        (bp,) = await src.fork(1)
        await bp.suspend()
    finally:
        await src.delete()
    return bp

async def arm_A(task):
    await drive("A", task, await new_box(task))

async def arm_B(task):
    bp = await branch_point(task)
    try:
        (c,) = await bp.fork(1)
    finally:
        await bp.delete()
    await drive("B", task, c)

async def arm_C(task, k=6):
    bp = await branch_point(task)
    try:
        copies = await bp.fork(k)
    finally:
        await bp.delete()
    await asyncio.gather(*(drive("C", task, c) for c in copies), return_exceptions=True)

async def arm_D(task, k=6):
    boxes = await asyncio.gather(*(new_box(task) for _ in range(k)))
    await asyncio.gather(*(drive("D", task, b) for b in boxes), return_exceptions=True)

async def arm_E(task, k=6):
    bp, fresh = await asyncio.gather(branch_point(task), asyncio.gather(*(new_box(task) for _ in range(k))))
    try:
        copies = await bp.fork(k)
    finally:
        await bp.delete()
    await asyncio.gather(*(drive("F", task, c) for c in copies), *(drive("R", task, b) for b in fresh),
                         return_exceptions=True)

async def main(phase, rounds, task_ids):
    tasks = [load_tbench_task(ROOT / t) for t in task_ids]
    if phase == 1:
        jobs = [(f, t) for t in tasks for f in (arm_A, arm_B) for _ in range(rounds)]
        width = 4
    elif phase == 2:
        jobs = [(f, t) for t in tasks for f in (arm_C, arm_D) for _ in range(rounds)]
        width = 2  # two groups of six at a time: 12 runs
    else:
        policy._slots = asyncio.Semaphore(8)
        jobs = [(arm_E, t) for t in tasks for _ in range(rounds)]
        width = 2
    random.Random(phase).shuffle(jobs)
    slots = asyncio.Semaphore(width)
    async def one(f, t):
        async with slots:
            if policy.closing:
                raise BudgetExceeded("plan limit")
            t0 = time.time()
            try:
                await f(t)
                print(f"{time.strftime('%H:%M:%S')} {f.__name__} {t.id} done in {time.time()-t0:.0f}s", flush=True)
            except Exception as e:
                print(f"{time.strftime('%H:%M:%S')} {f.__name__} {t.id} {type(e).__name__}: {str(e)[:200]}", flush=True)
                raise
    res = await asyncio.gather(*(one(f, t) for f, t in jobs), return_exceptions=True)
    print(f"phase {phase}: {sum(not isinstance(r, BaseException) for r in res)}/{len(res)} jobs ok; plan {policy.plan_use}")

asyncio.run(main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]))
