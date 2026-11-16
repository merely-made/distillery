# Copyright 2026 Mark Alan Boykin
# SPDX-License-Identifier: MPL-2.0
"""Relay test-only setup and reclaim over SSH. Tensors travel over Iroh."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from queue import Empty, Queue
import shlex
import subprocess
from threading import Thread

SSH = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
       "-o", "ConnectTimeout=5", "-o", "UpdateHostKeys=no"]
WIRE = "ESP_STAGE "
TEST = "physical_stages::smollm2_physical_stages"
TIMEOUT = 300


class Process:
    def __init__(self, stack, host, remote_command, errors):
        command = SSH + ["--", host, remote_command]
        self.host = host
        self.queue = Queue()
        self.child = stack.enter_context(subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=errors, text=True, encoding="utf-8", bufsize=1,
        ))
        stack.callback(self.stop)
        Thread(target=self.collect, daemon=True).start()

    def collect(self):
        try:
            for line in self.child.stdout:
                # Libtest prefixes its first line with the test name.
                _, marker, body = line.partition(WIRE)
                if marker:
                    self.queue.put(body)
        finally:
            self.queue.put(None)

    def read(self):
        try:
            body = self.queue.get(timeout=TIMEOUT)
        except Empty as error:
            raise RuntimeError(f"{self.host} timed out waiting for a stage message") from error
        if body is None:
            raise RuntimeError(f"{self.host} closed its stage stream before completion")
        return json.loads(body)

    def send(self, message):
        self.child.stdin.write(json.dumps(message) + "\n")
        self.child.stdin.flush()

    def stop(self):
        # EOF also lets the remote test unwind its receive call on an early exit.
        self.child.stdin.close()
        try:
            self.child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.child.kill()
            self.child.wait()


def remote_command(role, binary, library, gpu, row=None, checkpoint=None):
    args = ["env", f"ESP_STAGE_ROLE={role}", f"ESP_STAGE_LIBRARY={library}",
            f"ESP_STAGE_GPU={gpu}"]
    if role == "coordinator":
        # Make accidental overwrite of a previous receipt a runner error.
        args += [f"ESP_STAGE_ROW={row}", f"ESP_STAGE_CHECKPOINT={checkpoint}"]
    args += ["timeout", "--kill-after=10s", "12m", binary, "--ignored", "--exact",
             TEST, "--nocapture", "--test-threads=1"]
    command = shlex.join(args)
    if role == "coordinator":
        command = f"test ! -e {shlex.quote(checkpoint)} && {command}"
    return command


def host_evidence(host, binary, library):
    probe = (
        "set -e; hostname; cat /proc/sys/kernel/random/boot_id; "
        f"sha256sum -- {shlex.quote(binary)} {shlex.quote(library)}"
    )
    output = subprocess.check_output(
        SSH + ["--", host, probe], text=True, encoding="utf-8", timeout=120,
    ).splitlines()
    hostname, boot, binary_hash, library_hash = output
    return {"ssh_host": host, "hostname": hostname, "boot_id": boot,
            "binary_sha256": binary_hash.split()[0], "library_sha256": library_hash.split()[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coordinator", required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--binary", required=True, help="Same absolute test-binary path on both hosts")
    parser.add_argument("--library", required=True, help="Separate copies of the same prepared Redb library")
    parser.add_argument("--row", required=True)
    parser.add_argument("--coordinator-checkpoint", required=True, help="Fresh checkpoint JSON path on coordinator")
    parser.add_argument("--receipt-dir", type=Path, required=True)
    parser.add_argument("--gpu", choices=["integrated", "discrete"], default="integrated")
    args = parser.parse_args()

    args.receipt_dir.mkdir(parents=True, exist_ok=False)
    hosts = [host_evidence(host, args.binary, args.library)
             for host in (args.coordinator, args.worker)]
    a, b = hosts
    if a["boot_id"] == b["boot_id"]:
        raise RuntimeError("both SSH targets report the same Linux boot identity")
    for field in ("binary_sha256", "library_sha256"):
        if a[field] != b[field]:
            raise RuntimeError(f"stage hosts have different {field}")

    with ExitStack() as stack:
        def start(host, role):
            errors = stack.enter_context((args.receipt_dir / f"{role}.stderr.log").open("xb"))
            command = remote_command(
                role, args.binary, args.library, args.gpu, args.row, args.coordinator_checkpoint,
            )
            return Process(stack, host, command, errors)

        worker = start(args.worker, "worker")
        coordinator = start(args.coordinator, "coordinator")
        coordinator.send(worker.read())      # Worker endpoint and authenticated identities.
        worker.send(coordinator.read())      # Coordinator endpoint and exact stage input.
        worker.send(coordinator.read())      # Signed mesh post's job ID.
        coordinator.send(worker.read())      # Active lease ID on the other host.
        if coordinator.read() != "reclaim":
            raise RuntimeError("coordinator did not request reclaim")
        worker.send("reclaim")
        reclaimed = worker.read()
        coordinator.send(reclaimed)
        result = coordinator.read()
        worker.send("finish")
        worker_stats = worker.read()

        for process in (worker, coordinator):
            if process.child.wait(timeout=30):
                raise RuntimeError(f"{process.host} stage test exited with failure")

    # Boot IDs are only needed for the same-host check above.
    for host in hosts:
        del host["boot_id"]
    receipt = {"schema": "distillery.physical-stages/v1", "hosts": hosts,
               "result": result, "worker": worker_stats, "owner_reclaim": reclaimed}
    with (args.receipt_dir / "receipt.json").open("x", encoding="utf-8") as out:
        json.dump(receipt, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
