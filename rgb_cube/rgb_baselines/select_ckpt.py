"""Development-set checkpoint selection for every Keepout run (steps 1500/3000/4500),
test evaluation of the rank sweep, and test (and base-forgetting) evaluation of selected checkpoints.

Resources: evaluations on GPU EVAL_GPU (1) only, each needing >= 12 GB free there; at most two streams of 14 workers. A stream starts
a job only if our running trainings' threads + DoRM's evaluation workers + the other stream + 14 stay within
48 cores at night and 32 by day (all running evaluations, ours or other scripts', count 14 each).
Stream 1 also yields while logs/div_waiting exists.
Selection: highest development success out of 128 resets disjoint from the test panels; ties -> later step.
"""
import json, os, shutil, subprocess, threading, time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev

ROOT = Path.home() / "dgn_rgb"
os.chdir(ROOT)
B = "runs/baselines"
S = Path(f"{B}/select")
PY = ".venv/bin/python"
STEPS = (1500, 3000, 4500)
ENV = dict(os.environ, PYTHONPATH=str(ROOT / "preload"), MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
           LP_NUM_THREADS="1", PYTHONWARNINGS="ignore", OMP_NUM_THREADS="1")
EVAL_GPU = os.environ.get("EVAL_GPU", "1")
ENV["CUDA_VISIBLE_DEVICES"] = EVAL_GPU

# label -> (method, run dir, existing final-step test eval dir, existing base-after eval dir or None)
RUNS = {}
for m, short in (("ours", "ours"), ("tail", "tail"), ("finetune", "ft"), ("replay", "replay")):
    RUNS[f"{m}_s0"] = (m, f"{B}/{short}_keepout", f"{B}/eval/{short}_keepout",
                       f"{B}/eval/{short}_keepout_base" if m in ("finetune", "replay") else None)
    for s in (1, 2):
        RUNS[f"{m}_s{s}"] = (m, f"{B}/seeds/{m}_keepout_s{s}", f"{B}/seeds/eval/{m}_keepout_s{s}",
                             f"{B}/seeds/eval/{m}_keepout_s{s}_base" if m in ("finetune", "replay") else None)
for v in ("dorm_a1", "dorm_a01", "dormctx_a1", "dormctx_a01"):
    RUNS[v] = (v, f"{B}/dorm/{v}_keepout", f"{B}/dorm/eval/{v}_keepout", None)
for r in (32, 64):
    for s in (0, 1, 2):
        RUNS[f"r{r}_s{s}"] = (f"ours_r{r}", f"{B}/rank/ours_r{r}_s{s}", f"{B}/rank/eval/ours_r{r}_s{s}", None)


def log(msg):
    print(f"[{datetime.now(timezone.utc):%H:%M:%S}Z] {msg}", flush=True)


def running(pattern):
    return subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0


def after05():  # daytime (02:00-20:00 UTC): smaller core budget
    return 2 <= datetime.now(timezone.utc).hour < 20


def training_threads():
    """Threads of our running trainings (each process's OMP_NUM_THREADS)."""
    total = 0
    found = subprocess.run(["pgrep", "-f", "-m rgb_baselines.train"], capture_output=True, text=True).stdout.split()
    for pid in found:
        try:
            env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
            omp = [e for e in env if e.startswith(b"OMP_NUM_THREADS=")]
            total += int(omp[0].split(b"=")[1]) if omp else 3
        except (OSError, ValueError):
            pass
    return total


EVALS = "-m (rgb_cube.benchmark evaluate|rgb_baselines.develop|rgb_baselines.diversity|baselines.domain_expansion)"


def evaluations():
    found = subprocess.run(["pgrep", "-f", "--", EVALS], capture_output=True, text=True).stdout.split()
    return len(found)


def gpu_free_gb():
    out = subprocess.run(["/home/salman/dgn_metaworld/.venv/bin/python", "-c",
                          f"import torch;print(torch.cuda.mem_get_info({EVAL_GPU})[0]/2**30)"],
                         capture_output=True, text=True).stdout.strip()
    try:
        return float(out.splitlines()[-1])
    except (ValueError, IndexError):
        return 0.


def may_start(stream):
    """Start an evaluation (14 workers, GPU 0) only within the core budget: 48 at night, 32 by day.
    Counts our running trainings' threads and 14 cores per running evaluation (ours, DoRM's, run_div's)."""
    if stream == 1 and Path("logs/div_waiting").exists():
        return False  # leave room for the diversity trainings
    if training_threads() + 14 * evaluations() + 14 > (32 if after05() else 48):
        return False
    return gpu_free_gb() >= 12  # one 14-worker evaluation needs about 10 GB


def trained(run):
    return (Path(run) / "DONE.json").exists() and (Path(run) / "inference.pt").exists()


def succ(path):
    f = Path(path) / "summary.json"
    return json.loads(f.read_text())["successes"] if f.exists() else None


def dev_dir(label, step): return S / "dev" / f"{label}_step{step}"
def test_dir(label, step): return S / "test" / f"{label}_step{step}"


def selected(label):
    devs = {st: succ(dev_dir(label, st)) for st in STEPS}
    if any(v is None for v in devs.values()):
        return None
    return max(STEPS, key=lambda st: (devs[st], st))


def jobs():
    """All jobs currently ready: (key, command, out)."""
    ready = []
    for label, (m, run, final_test, final_base) in RUNS.items():
        if not trained(run):
            continue
        if m.startswith("ours_r") and succ(final_test) is None:
            ready.append((f"test:{label}", ["-m", "rgb_cube.benchmark", "evaluate", "--task", "keepout", "--base",
                          "models/base.pt", "--checkpoint", f"{run}/inference.pt", "--workers", "14", "--device", "cuda",
                          "--out", final_test], final_test))
        for st in STEPS:
            out = dev_dir(label, st)
            ready.append((f"dev:{label}:{st}", ["-m", "rgb_baselines.develop", "--task", "keepout", "--base",
                          "models/base.pt", "--checkpoint", f"{run}/step_{st:06d}.pt", "--workers", "14",
                          "--out", str(out)], out))
        sel = selected(label)
        if sel is not None and sel != STEPS[-1]:
            out = test_dir(label, sel)
            ready.append((f"seltest:{label}", ["-m", "rgb_cube.benchmark", "evaluate", "--task", "keepout", "--base",
                          "models/base.pt", "--checkpoint", f"{run}/step_{sel:06d}.pt", "--workers", "14",
                          "--device", "cuda", "--out", str(out)], out))
            if final_base:
                spec = S / "specs" / f"{label}_step{sel}_base.json"
                spec.parent.mkdir(parents=True, exist_ok=True)
                spec.write_text(json.dumps(dict(mode="shared_generator", skill=f"{run}/step_{sel:06d}.pt",
                                                skill_base="models/base.pt")))
                out = test_dir(label, sel).with_name(f"{label}_step{sel}_base")
                ready.append((f"selbase:{label}", ["-m", "rgb_cube.benchmark", "evaluate", "--task", "base",
                              "--base", "models/base.pt", "--policy", "rgb_baselines.policy:build", "--checkpoint",
                              str(spec), "--workers", "14", "--device", "cuda", "--out", str(out)], out))
    return ready


def all_done():
    if not all(trained(run) for _, run, _, _ in RUNS.values()):
        return False
    return all(succ(out) is not None or key in FAILED for key, _, out in jobs())


CLAIMED, FAILED, LOCK, ATTEMPTS = set(), set(), threading.Lock(), {}


def stream(i):
    while not all_done():
        with LOCK:  # check the budget and start under one lock, so both streams never overbook
            job = None
            if may_start(i):
                todo = [j for j in jobs() if j[0] not in CLAIMED and succ(j[2]) is None]
                job = todo[0] if todo else None
            if job:
                CLAIMED.add(job[0])
                key, cmd, out = job
                if Path(out).exists() and succ(out) is None:
                    shutil.rmtree(out)  # partial output of a failed attempt
                handle = open(f"logs/select_{key.replace(':', '_')}.log", "w")
                process = subprocess.Popen([PY, *cmd], env=ENV, stdout=handle, stderr=subprocess.STDOUT)
                time.sleep(5)
        if job is None:
            time.sleep(60)
            continue
        ok = process.wait() == 0
        handle.close()
        if ok and succ(out) is not None:
            log(f"stream {i} {key} {succ(out)}")
        else:
            ATTEMPTS[key] = ATTEMPTS.get(key, 0) + 1
            if ATTEMPTS[key] >= 3:
                FAILED.add(key)
                log(f"stream {i} {key} FAILED (3 attempts)")
            else:
                with LOCK:
                    CLAIMED.discard(key)  # retry later
                log(f"stream {i} {key} failed, attempt {ATTEMPTS[key]}; will retry")


def summary():
    lines = ["Keepout checkpoint selection on 128 development resets (disjoint from the test panels).",
             "test = /256 on the held-out panel; final = step 4500; sel = selected step.", ""]
    groups = {}
    for label, (m, run, final_test, final_base) in RUNS.items():
        sel = selected(label)
        fin = succ(final_test)
        st = succ(final_test) if sel == STEPS[-1] else succ(test_dir(label, sel)) if sel else None
        base_fin = succ(final_base) if final_base else None
        base_sel = (base_fin if sel == STEPS[-1] else succ(test_dir(label, sel).with_name(f"{label}_step{sel}_base"))) \
            if final_base and sel else None
        devs = [succ(dev_dir(label, s)) for s in STEPS]
        lines.append(f"{label:14s} dev(1500/3000/4500)={devs}  selected={sel}  test final={fin} sel={st}"
                     + (f"  base after final={base_fin} sel={base_sel}" if final_base else ""))
        groups.setdefault(m, []).append((fin, st, base_fin, base_sel))
    lines += ["", f"{'method':12s} {'n':>2s} {'final mean (sd)':>16s} {'selected mean (sd)':>19s} {'base after final/sel':>21s}"]

    def ms(vals):
        vals = [v for v in vals if v is not None]
        if not vals:
            return "-"
        return f"{mean(vals):.1f}" + (f" ({stdev(vals):.1f})" if len(vals) > 1 else "")
    for m, rows in groups.items():
        base = f"{ms([r[2] for r in rows])} / {ms([r[3] for r in rows])}" if rows[0][2] is not None else ""
        lines.append(f"{m:12s} {len(rows):2d} {ms([r[0] for r in rows]):>16s} {ms([r[1] for r in rows]):>19s} {base:>21s}")
    (S / "SELECT_SUMMARY.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    (S / "dev").mkdir(parents=True, exist_ok=True)
    (S / "test").mkdir(parents=True, exist_ok=True)
    log("start")
    threads = [threading.Thread(target=stream, args=(i,)) for i in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    summary()
    log(f"ALL DONE failed={sorted(FAILED)}")
