#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Automated Work-Stealing Daemon for CelebA-HQ 2,824 Attack.
- Periodically performs bidirectional rsync between Server A and Blackwell.
- Monitors whether Blackwell has completed its assigned Shard 2/3.
- Once Blackwell finishes Shard 2, automatically launches reverse-order work-stealing
  on Blackwell to consume remaining unfinished images from the back (while Server A computes from the front).
- Terminates automatically when all 2,824 protected images are completed.
"""

import os
import sys
import time
import subprocess
import glob
from datetime import datetime

LOCAL_DIR = "/data2/deepfake/fsbench/prot/celebahq_test2824_cw8"
REMOTE_HOST = "deepfake@BLACKWELL_HOST"
REMOTE_PORT = "2222"
REMOTE_DIR = "/home/deepfake/fsbench/prot/celebahq_test2824_cw8"
SSH_PASS = os.environ["BW_PASS"]
TOTAL_TARGET = 2824
CHECK_INTERVAL = 60  # seconds

def log(msg):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {msg}", flush=True)

def run_cmd(cmd, timeout=30):
    try:
        res = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)
        return res.returncode, res.stdout.strip(), res.stderr.strip()
    except subprocess.TimeoutExpired:
        return -1, "", "Timeout"

def sync_results():
    # 1. Pull from Blackwell to Server A
    pull_cmd = f"sshpass -p '{SSH_PASS}' rsync -a -e 'ssh -p {REMOTE_PORT} -o StrictHostKeyChecking=no' {REMOTE_HOST}:{REMOTE_DIR}/ {LOCAL_DIR}/"
    run_cmd(pull_cmd, timeout=60)

    # 2. Push from Server A to Blackwell
    push_cmd = f"sshpass -p '{SSH_PASS}' rsync -a -e 'ssh -p {REMOTE_PORT} -o StrictHostKeyChecking=no' {LOCAL_DIR}/ {REMOTE_HOST}:{REMOTE_DIR}/"
    run_cmd(push_cmd, timeout=60)

def is_blackwell_running():
    cmd = f"sshpass -p '{SSH_PASS}' ssh -p {REMOTE_PORT} -o StrictHostKeyChecking=no {REMOTE_HOST} 'pgrep -f \"attack_celebahq_test2824_cw8.py\"'"
    code, stdout, _ = run_cmd(cmd, timeout=15)
    return code == 0 and len(stdout.strip()) > 0

def launch_blackwell_assist():
    cmd = (
        f"sshpass -p '{SSH_PASS}' ssh -p {REMOTE_PORT} -o StrictHostKeyChecking=no {REMOTE_HOST} "
        f"'nohup /home/deepfake/miniforge3/envs/instantid/bin/python /home/deepfake/Proactive_Defense/attack_celebahq_test2824_cw8.py "
        f"--shard 0 --num_shards 1 --reverse --gpu 0 --steps 200 "
        f"> /home/deepfake/Proactive_Defense/attack_bw_assist.log 2>&1 &'"
    )
    code, stdout, stderr = run_cmd(cmd, timeout=30)
    return code == 0

def get_completed_count():
    files = glob.glob(f"{LOCAL_DIR}/*.png")
    return len(files)

def main():
    log("=== Starting Automated Work-Stealing Daemon ===")
    os.makedirs(LOCAL_DIR, exist_ok=True)
    assist_launched = False

    while True:
        try:
            # 1. Bidirectional sync
            sync_results()

            # 2. Count progress
            done = get_completed_count()
            pct = (done / TOTAL_TARGET) * 100.0
            log(f"Progress: {done}/{TOTAL_TARGET} images ({pct:.2f}%)")

            if done >= TOTAL_TARGET:
                log("🎉 All 2,824 images successfully completed! Daemon exiting.")
                break

            # 3. Check Blackwell status
            bw_running = is_blackwell_running()

            if not bw_running and not assist_launched:
                log("⚡ Blackwell is idle (completed initial shard)! Launching reverse-order work-stealing assist...")
                success = launch_blackwell_assist()
                if success:
                    assist_launched = True
                    log("✅ Successfully launched reverse assist on Blackwell!")
                else:
                    log("⚠️ Failed to launch assist on Blackwell, will retry on next tick.")
            elif not bw_running and assist_launched:
                # Assist was launched earlier but has finished or died
                # Check if still incomplete
                if done < TOTAL_TARGET:
                    log("⚡ Blackwell assist finished an iteration. Re-checking remaining...")
                    success = launch_blackwell_assist()
                    if success:
                        log("✅ Re-launched reverse assist on Blackwell.")

        except Exception as e:
            log(f"Error in daemon tick: {e}")

        time.sleep(CHECK_INTERVAL)

if __name__ == "__main__":
    main()
