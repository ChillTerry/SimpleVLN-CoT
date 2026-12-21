import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class LaunchTests(unittest.TestCase):
    def test_server_health_and_gpu_mapping(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            fake = path / 'vllm'
            fake.write_text(f'#!{sys.executable}\n' + '''import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
Path(os.environ['CAPTURE']).write_text(json.dumps({'devices': os.environ['CUDA_VISIBLE_DEVICES'], 'args': sys.argv[1:]}))
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == '/health' else 404)
        self.end_headers()
    def log_message(self, *args): pass
HTTPServer(('127.0.0.1', int(sys.argv[sys.argv.index('--port') + 1])), Handler).serve_forever()
''')
            fake.chmod(0o755)
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                port = sock.getsockname()[1]
            env = {**os.environ, 'PATH': str(path) + os.pathsep + os.environ['PATH'],
                   'MODEL_PATH': 'mock', 'LOG_DIR': str(path / 'logs'), 'BASE_PORT': str(port),
                   'CUDA_VISIBLE_DEVICES': '4,7', 'NUM_GPUS': '2', 'TP_SIZE': '2',
                   'STARTUP_TIMEOUT': '5', 'PYTHON': sys.executable, 'CAPTURE': str(path / 'capture'),
                   'http_proxy': 'http://127.0.0.1:1', 'HTTP_PROXY': 'http://127.0.0.1:1',
                   'no_proxy': '', 'NO_PROXY': ''}
            env.pop('GPU_MEMORY_UTILIZATION', None)
            try:
                result = subprocess.run(['bash', str(ROOT / 'scripts/serve_vllm.sh')],
                                        env=env, capture_output=True, text=True, timeout=15)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                captured = json.loads((path / 'capture').read_text())
                self.assertEqual(captured['devices'], '4,7')
                self.assertEqual(captured['args'][captured['args'].index('--gpu-memory-utilization') + 1], '0.60')
                self.assertNotIn('--compilation-config', captured['args'])
                self.assertIn('is ready', result.stdout)
            finally:
                for pid_file in (path / 'logs').glob('*/server.pids'):
                    for pid in pid_file.read_text().splitlines():
                        try: os.kill(int(pid), signal.SIGTERM)
                        except ProcessLookupError: pass

    def test_occupied_port_and_invalid_tp_fail_before_launch(self):
        with tempfile.TemporaryDirectory() as folder, socket.socket() as sock:
            sock.bind(('0.0.0.0', 0))
            env = {**os.environ, 'MODEL_PATH': 'mock', 'LOG_DIR': folder,
                   'BASE_PORT': str(sock.getsockname()[1]), 'CUDA_VISIBLE_DEVICES': '0',
                   'PYTHON': sys.executable}
            for tp in ('0', '1'):
                result = subprocess.run(['bash', str(ROOT / 'scripts/serve_vllm.sh'), '1', tp],
                                        env=env, capture_output=True, text=True, timeout=10)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(list(Path(folder).glob('*/server.pids')))

    def test_disabled_or_empty_gpu_selection_is_not_overridden(self):
        with tempfile.TemporaryDirectory() as folder:
            env = {**os.environ, 'MODEL_PATH': 'mock', 'LOG_DIR': folder,
                   'PYTHON': sys.executable}
            for devices in ('', '-1', '0,', ',0', '0,,1'):
                with self.subTest(devices=devices):
                    result = subprocess.run(
                        ['bash', str(ROOT / 'scripts/serve_vllm.sh'), '1', '1'],
                        env={**env, 'CUDA_VISIBLE_DEVICES': devices},
                        capture_output=True, text=True, timeout=10)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('CUDA_VISIBLE_DEVICES', result.stdout)
                    self.assertFalse(list(Path(folder).glob('*/server.pids')))

    def test_eval_forwards_explicit_urls_and_stops_on_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            fake = path / 'python with spaces'
            fake.write_text(f'#!{sys.executable}\n' + '''import json, os, sys
from pathlib import Path
with Path(os.environ['CAPTURE']).open('a') as stream:
    stream.write(json.dumps(sys.argv[1:]) + '\\n')
sys.exit(9)
''')
            fake.chmod(0o755)
            env = {**os.environ, 'PYTHON': str(fake), 'EXP_NAME': 'mock',
                   'CAPTURE': str(path / 'capture'), 'VLLM_BASE_URL': 'https://host:8443/v1',
                   'POLICY_FORMAT': 'cot', 'MAX_COMPLETION_TOKENS': '1234', 'SAVE_VIDEO': '1'}
            result = subprocess.run(['bash', str(ROOT / 'scripts/eval.sh')],
                                    cwd=folder, env=env, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 9)
            lines = (path / 'capture').read_text().splitlines()
            self.assertEqual(len(lines), 1)
            argv = json.loads(lines[0])
            self.assertEqual(argv[argv.index('--vllm_base_url') + 1], env['VLLM_BASE_URL'])
            self.assertEqual(argv[argv.index('--policy-format') + 1], 'cot')
            self.assertEqual(argv[argv.index('--cot-prompt-version') + 1], 'simplevln_subgoals_summary_v3')
            self.assertEqual(argv[argv.index('--max-completion-tokens') + 1], '1234')
            self.assertIn('--save-video', argv)

    def test_ce_rejects_other_protocols_before_starting_habitat(self):
        for key, value in (('COT_PROMPT_VERSION', 'v3'), ('COT_PROMPT_VERSION', 'v4'),
                           ('COT_PROMPT_VERSION', 'historical'), ('POLICY_FORMAT', 'legacy')):
            with self.subTest(value=value):
                env = {**os.environ, 'HABITAT_PYTHON': '/unused', 'EXP_NAME': 'test', key: value}
                result = subprocess.run(['bash', str(ROOT / 'scripts/eval.sh'), 'rxr'],
                                        env=env, capture_output=True, text=True, check=False)
                self.assertEqual(result.returncode, 2)
                self.assertIn('simplevln_subgoals_summary_v3', result.stderr)

    def test_eval_selects_benchmark_and_scopes_cpu_renderer(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            fake = path / 'Habitat python'
            fake.write_text(f'#!{sys.executable}\n' + '''import json, os, sys
with open(os.environ['CAPTURE'], 'a') as stream:
    keys = ('LD_LIBRARY_PATH', 'CUDA_VISIBLE_DEVICES', 'GALLIUM_DRIVER', 'LP_NUM_THREADS',
            'OPENBLAS_NUM_THREADS', 'SAVE_METADATA')
    print(json.dumps([sys.argv[1:], [os.environ.get(key) for key in keys]]), file=stream)
''')
            fake.chmod(0o755)
            capture = path / 'capture'
            env = {**os.environ, 'HABITAT_PYTHON': str(fake), 'PYTHON': '/unused', 'EXP_NAME': 'test',
                   'CAPTURE': str(capture), 'VLLM_BASE_URL': 'https://host:8443/v1', 'VLLM_MODEL_NAME': 'served',
                   'CUDA_VISIBLE_DEVICES': '7,4', 'LD_LIBRARY_PATH': '/unused', 'SAVE_METADATA': '0',
                   'HM3D_ROOT': 'scenes', 'LHPR_EPISODE_ARCHIVE': str(path / 'episodes.zip')}
            for key in ('PASS_K', 'SPLIT_NUM', 'SIM_GPU_IDS', 'LP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                        'SAVE_VIDEO', 'POLICY_FORMAT', 'COT_PROMPT_VERSION', 'LHPR_PILOT'):
                env.pop(key, None)
            command = ['bash', str(ROOT / 'scripts/eval.sh')]

            def run(*arguments, **overrides):
                capture.unlink(missing_ok=True)
                subprocess.run([*command, *arguments], cwd=folder, env={**env, **overrides},
                               check=True, capture_output=True, timeout=10)
                return [json.loads(line) for line in capture.read_text().splitlines()]

            default = run()
            self.assertEqual(len(default), 2)
            for (argv, settings), benchmark in zip(default, ('r2r', 'rxr')):
                self.assertEqual(argv[0], 'vln/eval.py')
                self.assertEqual(argv[argv.index('--exp-config') + 1], f'config/vln_{benchmark}.yaml')
                self.assertEqual(argv[argv.index('--pass-k') + 1], '1')
                self.assertEqual(argv[argv.index('--sim-gpu-ids') + 1], '0')
                self.assertEqual(argv[argv.index('--policy-format') + 1], 'cot')
                self.assertNotIn('--max-action-history', argv)
                self.assertEqual(argv[argv.index('--cot-prompt-version') + 1], 'simplevln_subgoals_summary_v3')
                self.assertEqual(argv[argv.index('--split-num') + 1], '96')
                self.assertNotIn('--save-video', argv)
                self.assertEqual(settings[:2], ['/unused', '7,4'])

            [(cpu, settings)] = run('rxr', '--cpu', PASS_K='2')
            self.assertIn('--cpu', cpu)
            self.assertNotIn('--sim-gpu-ids', cpu)
            self.assertEqual(cpu[cpu.index('--split-num') + 1], '96')
            self.assertEqual(cpu[cpu.index('--pass-k') + 1], '2')
            self.assertEqual(settings, [None, '', 'llvmpipe', '2', '1', '0'])

            [(lhpr, _)] = run('lhpr', '--gpu', SIM_GPU_IDS='1,0', SAVE_VIDEO='1')
            self.assertEqual(lhpr[0], 'vln/eval_lhpr_vln.py')
            self.assertEqual(lhpr[lhpr.index('--gpu-device-id') + 1], '1')
            self.assertEqual(lhpr[lhpr.index('--hm3d-root') + 1], str(path / 'scenes'))
            self.assertEqual(lhpr[lhpr.index('--episode-archive') + 1], env['LHPR_EPISODE_ARCHIVE'])
            self.assertEqual(lhpr[lhpr.index('--vllm-base-url') + 1], env['VLLM_BASE_URL'])
            self.assertEqual(lhpr[lhpr.index('--vllm-model-name') + 1], 'served')
            self.assertEqual(lhpr[lhpr.index('--workers') + 1], '96')
            self.assertNotIn('--policy-format', lhpr)
            self.assertNotIn('--pilot', lhpr)
            self.assertTrue(lhpr[lhpr.index('--result-dir') + 1].endswith('/test/lhpr_vln'))
            self.assertIn('--save-video', lhpr)
            [(lhpr_cpu, _)] = run('--cpu', 'lhpr', SPLIT_NUM='4', POLICY_FORMAT='simplevln_lhpr', LHPR_PILOT='1')
            self.assertIn('--cpu', lhpr_cpu)
            self.assertNotIn('--gpu-device-id', lhpr_cpu)
            self.assertEqual(lhpr_cpu[lhpr_cpu.index('--workers') + 1], '4')
            self.assertNotIn('--policy-format', lhpr_cpu)
            self.assertIn('--pilot', lhpr_cpu)
            for policy in ('legacy', 'cot', 'unknown'):
                with self.subTest(policy=policy), self.assertRaises(subprocess.CalledProcessError) as error:
                    run('lhpr', POLICY_FORMAT=policy)
                self.assertEqual(error.exception.returncode, 2)
                self.assertIn(b'simplevln_lhpr', error.exception.stderr)
                self.assertFalse(capture.exists())


if __name__ == '__main__':
    unittest.main()


class GpuPresetTests(unittest.TestCase):
    def test_local_4b_and_remote_override(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "config.json"
            profile = ROOT.parent / "qwen3vl_gpu.py"
            env = dict(os.environ, MODEL_PATH=folder, VLN_INFERENCE_PROFILE="auto")
            for size, expected in [(4096, False), (2560, True)]:
                config.write_text(json.dumps(dict(model_type="qwen3_vl",
                    text_config=dict(hidden_size=size, num_hidden_layers=36))))
                args = subprocess.check_output([sys.executable, profile, "serve"], env=env, text=True).splitlines()
                self.assertEqual(bool(args), expected)
                if expected:
                    self.assertEqual(float(args[args.index("--gpu-memory-utilization")+1]), 0.8)
                    self.assertIn("--async-scheduling", args)
                    self.assertEqual(json.loads(args[args.index("--mm-processor-kwargs")+1])["max_pixels"], 307200)
            env.update(MODEL_PATH="", VLN_INFERENCE_PROFILE="qwen3vl_4b")
            self.assertGreater(int(subprocess.check_output([sys.executable, profile, "eval"], env=env)), 0)

    def test_4b_ce_workers_and_overrides(self):
        with tempfile.TemporaryDirectory() as folder:
            python = Path(folder) / 'runner'
            python.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
            python.chmod(0o755)
            env = dict(os.environ, HABITAT_PYTHON=str(python), EXP_NAME="test",
                       VLN_INFERENCE_PROFILE="qwen3vl_4b", VLLM_NUM_SERVERS="4")
            for name in ("SPLIT_NUM", "VLLM_BASE_URL"):
                env.pop(name, None)
            for flags, expected in [([], "80"), (["--gpu"], "23")]:
                if flags:
                    env["SPLIT_NUM"] = expected
                args = subprocess.check_output(["bash",str(ROOT / "scripts/eval.sh"),"rxr",*flags],
                                               env=env,text=True).splitlines()
                self.assertEqual(args[args.index("--split-num")+1], expected)
                self.assertEqual("--cpu" in args, not flags)
