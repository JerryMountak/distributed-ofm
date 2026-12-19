"""Start, run and collect one deployment run.

python -m scripts.run_deployment --episode 11 --run-dir runs/ep11 [--duration-s 200] [--mode remote]
python -m scripts.run_deployment --episode 11 --injection 1 --offset-step 0 --run-dir runs/c11_1_0 [--after-s 300]

Prepares the run directory, launches the relay, the cloud and one process per
edge node with a common start time t0, waits for them and prints the run
summary. A fresh run directory is a reset. With --injection the run is one
fault case (`runtime.main.case_segment`): from the previous fault's end to
--after-s after t_f, with t_f placed after a round by --offset-step.

--mode local:  all processes on this host (development).
--mode remote: the cloud runs here; the relay (the edge site's shared uplink)
  and the edges run in Docker on --edge-host, each edge pinned to its own CPUs.
  The image is built there from the synced source and tagged with the git
  commit. The cloud reaches the relay through an ssh tunnel, so the edge host
  never connects back. The cloud's t0 is corrected by the measured clock
  offset; deploy.json records image, CPUs, offsets and host load.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

from distributed_ofm.config import load_config
from distributed_ofm.data.eadro import PROJECT_ROOT
from distributed_ofm.runtime.main import CACHE, prepare
from distributed_ofm.runtime.summary import summarize_run

RUNTIME = [sys.executable, "-m", "distributed_ofm.runtime.main"]
RESERVED_CPUS = 2  # relay, OS and other host load; edges get the rest
START_S = 20  # remote: time from launch to t0


def run_local(roles, args, extra) -> list[int]:
    t0 = time.time() + 3
    common = ["--run-dir", str(args.run_dir), "--t0", str(t0), "--port", str(args.port), *extra]
    procs = []
    for role, options in roles:
        procs.append(subprocess.Popen([*RUNTIME, role.rstrip("0123456789"), *options, *common]))
        time.sleep(0.3)  # relay listens before the cloud and edges connect
    return [p.wait() for p in procs]


def ssh(host: str, command: str, check: bool = True) -> str:
    return subprocess.run(["ssh", "-o", "BatchMode=yes", host, command], check=check,
                          capture_output=True, text=True).stdout.strip()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=PROJECT_ROOT, check=True, capture_output=True, text=True).stdout.strip()


def clock_offset(host: str, probes: int = 20) -> dict:
    """Edge-host clock minus this host's clock, from the probe with the shortest round trip."""
    echo = "import sys, time; [print(time.time(), flush=True) for _ in sys.stdin]"
    p = subprocess.Popen(["ssh", "-o", "BatchMode=yes", host, f"python3 -u -c {shlex.quote(echo)}"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    best = None
    for _ in range(probes):
        t1 = time.time()
        p.stdin.write("\n")
        p.stdin.flush()
        remote = float(p.stdout.readline())
        t2 = time.time()
        if best is None or t2 - t1 < best[0]:
            best = (t2 - t1, remote - (t1 + t2) / 2)
    p.stdin.close()
    p.wait()
    return {"offset_ms": round(1000 * best[1], 1), "rtt_ms": round(1000 * best[0], 1)}


def host_info(host: str | None) -> dict:
    command = "lscpu | sed -n 's/^Model name: *//p'; nproc; cut -d' ' -f1-3 /proc/loadavg"
    out = ssh(host, command) if host else subprocess.run(command, shell=True, capture_output=True, text=True).stdout
    model, cpus, load = out.strip().splitlines()
    return {"cpu": model, "cpus": int(cpus), "load_1_5_15": [float(x) for x in load.split()]}


def build_image(host: str, remote_dir: str) -> str:
    """dofm:<commit> on the edge host; rebuilt when missing or when the source has local changes."""
    sources = ["src", "pyproject.toml", "README.md", "deploy"]
    dirty = bool(git("status", "--porcelain", "--", *sources))
    tag = f"dofm:{git('rev-parse', '--short', 'HEAD')}{'-dirty' if dirty else ''}"
    if dirty or ssh(host, f"docker image inspect {tag} >/dev/null 2>&1 && echo yes", check=False) != "yes":
        ssh(host, f"mkdir -p {remote_dir}/build")
        subprocess.run(["rsync", "-a", "--delete", "--exclude", "__pycache__", *sources, f"{host}:{remote_dir}/build/"],
                       cwd=PROJECT_ROOT, check=True)
        print(f"building {tag} on {host}")
        ssh(host, f"cd {remote_dir}/build && docker build -q -f deploy/Containerfile -t {tag} .")
    return tag


def remote_name(run_dir: Path) -> str:
    """Unique per run directory: its path under runs/ (e.g. arms-full_ample-validation-e11_i1_o0)."""
    try:
        return "-".join(run_dir.resolve().relative_to(PROJECT_ROOT / "runs").parts)
    except ValueError:
        return f"{run_dir.resolve().parent.name}-{run_dir.name}"


def edge_cpusets(cpus: int, n_edges: int) -> dict[str, str]:
    per_edge = (cpus - RESERVED_CPUS) // n_edges
    if per_edge < 1:
        sys.exit(f"{cpus} CPUs are too few for {n_edges} pinned edges")
    sets = {"relay": f"0-{RESERVED_CPUS - 1}"}
    for n in range(n_edges):
        first = RESERVED_CPUS + n * per_edge
        sets[f"edge{n}"] = f"{first}-{first + per_edge - 1}"
    return sets


def run_remote(roles, args, extra) -> list[int]:
    host, run_dir = args.edge_host, args.run_dir.resolve()
    home = ssh(host, "echo $HOME")
    name = remote_name(run_dir)
    remote_run = f"{home}/{args.remote_dir}/runs/{name}"
    image = build_image(host, args.remote_dir)
    ssh(host, f"mkdir -p {remote_run}")
    subprocess.run(["rsync", "-a", "--delete", f"{run_dir}/", f"{host}:{remote_run}/"], check=True)  # no stale logs

    edge_info, cloud_info = host_info(host), host_info(None)
    cpusets = edge_cpusets(edge_info["cpus"], len(roles) - 2)
    clock = clock_offset(host)
    t0 = time.time() + clock["offset_ms"] / 1000 + START_S  # edge-host clock
    common = f"--run-dir /run-dir --t0 {t0} --port {args.port} --relay-host dofm-{name}-relay {shlex.join(extra)}"
    names = {role: f"dofm-{name}-{role}" for role, _ in roles if role != "cloud"}
    reset = (f"docker network inspect dofm >/dev/null 2>&1 || docker network create dofm >/dev/null; "
             f"docker rm -f {' '.join(names.values())} >/dev/null 2>&1; ")
    launch = []
    for role, options in roles:
        if role == "cloud":
            continue
        publish = f"-p 127.0.0.1:{args.port}:{args.port}" if role == "relay" else ""
        launch.append(f"docker run -d --name {names[role]} --network dofm --cpuset-cpus {cpusets[role]} {publish} "
                      f"--user $(id -u):$(id -g) -e HOME=/tmp -v {remote_run}:/run-dir {image} "
                      f"{role.rstrip('0123456789')} {shlex.join(options)} {common} >/dev/null")
    ssh(host, reset + " && ".join(launch))

    tunnel = subprocess.Popen(["ssh", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
                               "-o", "ServerAliveInterval=15", "-L", f"{args.port}:127.0.0.1:{args.port}", host])
    try:
        cloud_t0 = t0 - clock["offset_ms"] / 1000  # this host's clock
        cloud = subprocess.run([*RUNTIME, "cloud", "--run-dir", str(run_dir), "--t0", str(cloud_t0),
                                "--port", str(args.port), "--relay-host", "127.0.0.1", *extra]).returncode
        remote_codes = ssh(host, f"docker wait {' '.join(names.values())}").split()
        codes = {"cloud": cloud, **dict(zip(names, map(int, remote_codes)))}
        for role, code in codes.items():
            if code and role in names:
                print(f"--- {role}\n" + ssh(host, f"docker logs --tail 30 {names[role]} 2>&1", check=False))
        subprocess.run(["rsync", "-a", f"{host}:{remote_run}/logs/", f"{run_dir}/logs/"], check=True)
    finally:
        tunnel.terminate()
        ssh(host, f"docker rm -f {' '.join(names.values())} >/dev/null 2>&1; rm -rf {remote_run}", check=False)
    deploy = {"mode": "remote", "edge_host": host, "image": image, "commit": git("rev-parse", "HEAD"),
              "cpusets": cpusets, "clock_start": clock, "clock_end": clock_offset(host),
              "edge_host_info": {**edge_info, "load_end": host_info(host)["load_1_5_15"]},
              "cloud_host_info": cloud_info}
    (run_dir / "deploy.json").write_text(json.dumps(deploy, indent=2) + "\n")
    return [codes[role] for role, _ in roles]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/dofm.json")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--duration-s", type=float, help="default: the episode length, or the case length")
    parser.add_argument("--injection", type=int, help="one fault case: the episode's injection index")
    parser.add_argument("--offset-step", type=int, default=0, help="case: t_f offset after a round, in windows")
    parser.add_argument("--after-s", type=float, default=300.0, help="case: run length after t_f")
    parser.add_argument("--port", type=int, default=7700)
    parser.add_argument("--mode", choices=("local", "remote"), default="local")
    parser.add_argument("--edge-host", default="toshinori", help="remote: ssh host for the relay and edges")
    parser.add_argument("--remote-dir", default="dofm", help="remote: working directory under the edge host's home")
    args = parser.parse_args()
    if args.run_dir.exists():
        sys.exit(f"{args.run_dir} exists; use a new run directory")

    case = None if args.injection is None else (args.injection, args.offset_step, args.after_s)
    prepare(args.cache, args.episode, args.config, args.run_dir, case=case)
    cfg = load_config(args.run_dir / "config.json")
    roles = [("relay", []), ("cloud", [])] + [(f"edge{n}", ["--node", str(n)]) for n in range(cfg.edge_nodes)]
    extra = ["--duration-s", str(args.duration_s)] if args.duration_s else []
    codes = run_local(roles, args, extra) if args.mode == "local" else run_remote(roles, args, extra)
    if any(codes):
        sys.exit(f"process exit codes: {dict(zip((r for r, _ in roles), codes))}")
    summary = summarize_run(args.run_dir)
    (args.run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "throughput"}, indent=2))


if __name__ == "__main__":
    main()
