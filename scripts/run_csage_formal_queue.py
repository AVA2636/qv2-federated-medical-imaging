#!/usr/bin/env python3
"""Serial C-SAGE-FL formal queue for the Xing polyp setting."""

import argparse
import os
import subprocess
import time
from pathlib import Path


def gpu_memory_used(gpu):
    output = subprocess.check_output([
        "nvidia-smi", f"--id={gpu}", "--query-gpu=memory.used",
        "--format=csv,noheader,nounits",
    ], text=True)
    return int(output.strip().splitlines()[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="/data/zy/datasets")
    parser.add_argument("--project-root", default="/home/zmh/csage-fl")
    parser.add_argument("--python", default="/home/zmh/flexfair_env/bin/python")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--max-used-mib", type=int, default=4000)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--kappa", type=float, default=5.0)
    parser.add_argument("--beta", type=float, default=0.2)
    parser.add_argument("--log-dir", default="output/csage_v2_formal_queue_logs")
    parser.add_argument("--method", default="csagev3")
    parser.add_argument("--ratios", default="0.01,0.05,0.1,0.25,0.5,1.0")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    args = parser.parse_args()

    project = Path(args.project_root)
    source_dir = project / "src"
    log_dir = project / args.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    ratios = [float(x) for x in args.ratios.split(",") if x]
    seeds = [int(x) for x in args.seeds.split(",") if x]
    jobs = [(ratio, seed) for ratio in ratios for seed in seeds]
    queue_log = log_dir / "queue.log"

    def log(message):
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{stamp}] {message}"
        print(line, flush=True)
        with queue_log.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    log(f"queued {len(jobs)} jobs; ratios={ratios}; seeds={seeds}")
    for index, (ratio, seed) in enumerate(jobs, start=1):
        ratio_tag = format(ratio, ".6g").replace(".", "p")
        job_log = log_dir / f"r{ratio_tag}_s{seed}.log"
        marker = (project / "output" / "public_small_sample" / f"r{ratio_tag}" /
                  args.method / f"s{seed}_w{args.beta:g}")
        global_files = list(marker.rglob("global.csv")) if marker.exists() else []
        complete = False
        for global_file in global_files:
            try:
                rows = sum(1 for line in global_file.open(encoding="utf-8") if line.strip())
            except OSError:
                rows = 0
            if rows >= max(1, args.epochs - 1):
                complete = True
                break
        if complete:
            log(f"[{index}/{len(jobs)}] skip existing ratio={ratio} seed={seed}")
            continue
        while True:
            used = gpu_memory_used(args.gpu)
            if used <= args.max_used_mib:
                break
            log(f"[{index}/{len(jobs)}] waiting ratio={ratio} seed={seed}; gpu_used={used} MiB")
            time.sleep(args.poll_seconds)
        command = [
            args.python, str(source_dir / "FedPublicTrain.py"),
            "--datapath", str(Path(args.data_root)) + "/",
            "--test_data_path", str(Path(args.data_root)) + "/",
            "--method", args.method, "--sample_ratio", str(ratio),
            "--sample_seed", str(seed), "--seed", str(seed),
            "--epoch", str(args.epochs), "--com_round", "1",
            "--csage_kappa", str(args.kappa), "--csage_beta", str(args.beta),
            "--num_workers", str(args.workers), "--start_test_epoch", "100",
            "--target_GPU", str(args.gpu), "--device", f"cuda:{args.gpu}",
        ]
        log(f"[{index}/{len(jobs)}] start ratio={ratio} seed={seed}")
        with job_log.open("w", encoding="utf-8") as handle:
            result = subprocess.run(command, cwd=source_dir, stdout=handle,
                                    stderr=subprocess.STDOUT, env=os.environ.copy())
        log(f"[{index}/{len(jobs)}] finish ratio={ratio} seed={seed} exit={result.returncode}")
        if result.returncode != 0:
            log(f"queue stopped after failure; inspect {job_log}")
            raise SystemExit(result.returncode)
    log("queue complete")


if __name__ == "__main__":
    main()
