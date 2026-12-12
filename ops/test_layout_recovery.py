"""Offline layout lifecycle checks with disposable host files, dummy commands and fake /proc."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

if __package__:
    from . import layout
else:
    import layout


ID = "test-deployment"
NONCE = "a" * 32
GPU = "".join(f"{i}, 2\n" for i in range(8))


class Host(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.gate = self.tmp/"gateway"
        self.engine = self.tmp/"engine"
        self.proc = self.tmp/"proc"
        (self.gate/"runs").mkdir(parents=True)
        (self.engine/"runs").mkdir(parents=True)
        (self.proc/"net").mkdir(parents=True)
        (self.proc/"net/tcp").write_text("header\n")
        self.control = self.gate/"runs"/(ID+"-launch")
        self.gateway = "replacement-gateway"
        self.roles = {}
        self.stopped = []
        self.sha = "b" * 64
        self.gpus = GPU

    def launch_files(self, legacy=False):
        self.control.mkdir()
        (self.control/"sha256").write_text(self.sha+"\n")
        (self.control/"exit").write_text("0\n")
        if not legacy:
            (self.control/"owner").write_text(NONCE)
            (self.control/"started").write_text("125")

    def actor(self, pid, group=None):
        base = self.engine if group else self.gate
        name = ID+"-"+group if group else self.gateway
        root = base/"runs"/name
        root.mkdir()
        (root/("serve.pid" if group else "gateway.pid")).write_text(str(pid))
        if group:
            (self.control/(group+".spawn")).write_text(str(pid))
        proc = self.proc/str(pid)
        (proc/"fd").mkdir(parents=True)
        (proc/"stat").write_text(f"{pid} (process) S 1")
        (proc/"cwd").symlink_to(base, target_is_directory=True)
        (proc/"fd/1").symlink_to(root/("serve.log" if group else "gateway.log"))
        args = ["vllm", "serve"] if group else ["gateway/serve.py", "--log", f"runs/{name}/routes.jsonl"]
        (proc/"cmdline").write_bytes("\0".join(args).encode()+b"\0")
        self.roles[name] = (proc, base, "launch/stop.sh" if group else "ops/stop-gateway.sh")

    def signal(self, argv, cwd):
        proc, base, script = self.roles[argv[2]]
        self.assertEqual((argv[:2], cwd), (["bash", script], base))
        self.stopped.append(argv[2])
        (proc/"stat").write_text("1 (gone) Z 1")
        return subprocess.CompletedProcess(argv, 0)

    def release(self, legacy=False, wait=None, clock=None, run=None):
        kind = type(self.tmp)

        def mapped(path):
            p = kind(path)
            return self.proc/p.relative_to("/proc") if p.is_relative_to("/proc") else p

        with ExitStack() as stack:
            stack.enter_context(patch("pathlib.Path", mapped))
            stack.enter_context(patch("fcntl.flock"))
            stack.enter_context(patch("subprocess.run", side_effect=run or self.signal))
            stack.enter_context(patch("subprocess.check_output", return_value=self.gpus))
            if wait:
                stack.enter_context(patch("time.sleep", side_effect=wait))
            if clock:
                stack.enter_context(patch("time.monotonic", side_effect=clock))
            return layout._release(str(self.engine), str(self.gate), ID, ["ep6", "pp2"],
                                   self.gateway, self.sha, None if legacy else NONCE)

    def test_stop_twice_with_replacement_gateway(self):
        self.launch_files()
        self.actor(100)
        self.actor(101, "ep6")
        self.actor(102, "pp2")
        self.assertEqual(self.release()["gateway"], self.gateway)
        self.release()
        self.assertEqual(self.stopped, [self.gateway, ID+"-ep6", ID+"-pp2"])

    def test_legacy_finished_control(self):
        self.launch_files(legacy=True)
        self.actor(100)
        self.release(legacy=True)
        self.assertEqual(self.stopped, [self.gateway])
        self.assertFalse((self.control/"cancel").exists())

    def test_cancel_before_dispatch(self):
        self.release()
        self.assertTrue((self.control/"cancel").exists())
        self.assertFalse(self.stopped)

    def test_wait_for_late_child(self):
        self.launch_files()
        (self.control/"exit").unlink()

        def delayed_exit(delay):
            self.assertTrue((self.control/"cancel").exists())
            self.assertFalse(self.stopped)
            self.actor(102, "pp2")
            (self.control/"exit").write_text("1")

        self.release(wait=delayed_exit)
        self.assertEqual(self.stopped, [ID+"-pp2"])

    def test_command_collision_and_pid_reuse(self):
        self.launch_files()
        self.actor(102, "pp2")
        (self.control/"sha256").write_text("different")
        with self.assertRaisesRegex(ValueError, "command"):
            self.release()
        self.assertFalse((self.control/"cancel").exists())
        (self.control/"sha256").write_text(self.sha)
        (self.proc/"102/cmdline").write_bytes(b"foreign\0")
        with self.assertRaisesRegex(ValueError, "identity"):
            self.release()
        self.assertFalse(self.stopped)

    def test_failed_signal_is_not_success(self):
        self.launch_files()
        self.actor(101, "ep6")
        with self.assertRaises(subprocess.CalledProcessError):
            self.release(run=lambda argv, cwd: subprocess.CompletedProcess(argv, 1))

    def test_missing_child_pid_and_late_publication(self):
        self.launch_files()
        self.actor(102, "ep6")
        pidfile = self.engine/"runs"/(ID+"-ep6")/"serve.pid"
        pidfile.write_text("")
        self.release(wait=lambda delay: pidfile.write_text("102"))
        self.assertEqual(self.stopped, [ID+"-ep6"])

    def test_legacy_launch_still_running(self):
        self.launch_files(legacy=True)
        self.actor(100)
        (self.control/"exit").unlink()
        with self.assertRaisesRegex(RuntimeError, "not quiescent"):
            self.release(legacy=True, clock=iter((1, 200)))
        self.assertFalse(self.stopped)

    def test_reject_symlink_and_wrong_log(self):
        self.launch_files()
        self.actor(100)
        fd = self.proc/"100/fd/1"
        fd.unlink()
        fd.symlink_to(self.tmp/"wrong.log")
        with self.assertRaisesRegex(ValueError, "identity"):
            self.release()
        directory = self.gate/"runs"/self.gateway
        directory.rename(self.tmp/"other")
        directory.symlink_to(self.tmp/"other", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "directory"):
            self.release()
        self.assertFalse(self.stopped)

    def test_preflight_rejects_occupied_or_missing_cards(self):
        with patch.object(layout, "ROOT", self.tmp), patch.object(layout, "sync_gateway") as sync:
            for data in (GPU.replace("0, 2", "0, 31"), GPU.split("\n", 1)[1]):
                with patch.object(layout, "remote", return_value=data):
                    with self.assertRaises(RuntimeError):
                        layout.launch({"run_id": ID, "layout": "A1"}, self.tmp/"runs"/ID)
            sync.assert_not_called()
            self.assertFalse((self.tmp/"runs"/ID).exists())

    def test_ssh_disconnect_retries_identical_payload(self):
        responses = [subprocess.CompletedProcess([], code, stdout=b"ok") for code in (255, 0)]
        with patch.object(layout.subprocess, "run", side_effect=responses) as ssh, \
                patch.object(layout.time, "sleep"):
            self.assertEqual(layout.remote("mock", payload=b"cancel", retry_safe=True), "ok")
            self.assertEqual(ssh.call_count, 2)
            first, second = ssh.call_args_list
            self.assertEqual(first, second)
            self.assertEqual(first.kwargs["input"], b"cancel")

    def test_busy_gpu_or_port_blocks_receipt(self):
        self.launch_files()
        self.gpus = GPU.replace("0, 2", "0, 5000")
        with self.assertRaisesRegex(RuntimeError, "incomplete service cleanup"):
            self.release(clock=iter((1, 2, 3, 400)))
        self.gpus = GPU
        (self.proc/"net/tcp").write_text("header\n0: 0100007F:1F40 0:0 0A\n")
        with self.assertRaisesRegex(RuntimeError, "8000"):
            self.release(clock=iter((1, 2, 3, 400)))

    def test_dispatch_retry_and_cancellation(self):
        # Dummy host commands only. No service, project lock or SSH session.
        out = self.tmp/"starts"
        cmd = (f"set -eu\necho first >> {out}\n"
               f"for i in $(seq 1 200); do test ! -e {self.control}/cancel; sleep .01; done\n"
               f"echo second >> {out}")
        script = "flock() { :; }; export -f flock\n" + layout._dispatch(str(self.control), cmd)
        self.sha = hashlib.sha256(cmd.encode()).hexdigest()
        subprocess.run(["bash", "-c", script], check=True)
        for _ in range(100):
            if out.exists():
                break
            time.sleep(.01)
        self.assertTrue(out.exists())
        subprocess.run(["bash", "-c", script], check=True)
        self.release()
        self.assertNotEqual((self.control/"exit").read_text().strip(), "0")
        self.assertEqual(out.read_text().splitlines(), ["first"])
        self.assertNotEqual(subprocess.run(["bash", "-c", script]).returncode, 0)

    def test_launch_commands_and_recovery_retry(self):
        root = self.tmp/"runs"/ID
        commands = []

        def remote(cmd, **kw):
            commands.append(cmd)
            subprocess.run(["bash", "-n", "-c", cmd], check=True)
            return GPU if cmd.startswith("nvidia-smi") else ""

        with patch.object(layout, "ROOT", self.tmp), patch.object(layout, "remote", side_effect=remote), \
                patch.object(layout, "sync_gateway"), patch.object(layout.time, "sleep"):
            layout.launch({"layout": "B4", "run_id": ID}, root)
            command = (root/"launch.remote.sh").read_text().removesuffix("\n")
            self.assertEqual(command.count(".spawn"), 4)
            self.assertEqual(command.count("180); do test !"), 4)
            self.assertIn("MOE_PP_CARDS=6,7", command)
            self.assertIn("MOE_PORT=18104", command)

            def released(cmd, **kw):
                compile(kw["payload"], "remote-stop", "exec")
                params = json.loads(shlex.split(cmd)[-1])
                self.assertEqual(params[5], hashlib.sha256(command.encode()).hexdigest())
                return json.dumps(dict(run_id=ID, gateway=params[4], launch_sha256=params[5],
                                       memory_used_mib={i: 2 for i in range(8)}))

            results = [subprocess.CompletedProcess([], code) for code in (255, 0)]
            with patch.object(layout, "remote", side_effect=released), \
                    patch.object(layout.subprocess, "run", side_effect=results) as recover:
                layout.stop(root, self.gateway)
                self.assertEqual(recover.call_count, 2)
            self.assertEqual(json.loads((root/"shutdown.json").read_bytes())["gateway"], self.gateway)
            (root/"shutdown.json").unlink()
            with patch.object(layout, "remote", side_effect=released), \
                    patch.object(layout.subprocess, "run", return_value=subprocess.CompletedProcess([], 23)):
                with self.assertRaises(subprocess.CalledProcessError):
                    layout.stop(root, self.gateway)
            self.assertFalse((root/"shutdown.json").exists())


if __name__ == "__main__":
    unittest.main()
