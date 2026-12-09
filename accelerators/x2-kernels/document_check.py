"""Launch one private document server, check an answer and confirm dispatch."""
import argparse
import json
import os
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent


def request(port, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data,
                                 {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=240) as response:
        return json.load(response)


@contextmanager
def server(log, hexagon=False, **env):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    command = [HERE / 'run-sme-document'] + (['--hexagon'] if hexagon else [])
    with log.open('wb') as output:
        proc = subprocess.Popen(command, env=dict(os.environ, PORT=str(port), **env),
                                stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    if request(port, '/health').get('status') == 'ok':
                        break
                except (OSError, urllib.error.URLError):
                    pass
                time.sleep(0.3)
            else:
                raise RuntimeError(f'Server startup failed. See {log}')
            yield port, proc.pid
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def chat(port, prompt, limit):
    return request(port, '/v1/chat/completions', dict(
        model='qwen4-cpu', messages=[dict(role='user', content=prompt)], temperature=0,
        seed=42, max_tokens=limit, cache_prompt=False, chat_template_kwargs={'enable_thinking': False}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hexagon', action='store_true')
    args = parser.parse_args()
    with tempfile.NamedTemporaryFile(prefix='qwen-document-', suffix='.log', delete=False) as f:
        log = Path(f.name)
    print(f'Server log: {log}', flush=True)
    with server(log, args.hexagon, LLAMA_ARG_LOG_VERBOSITY='5') as (port, pid):
        prompt = '\n'.join(f'Shelf {i} holds paper.' for i in range(120))
        reply = chat(port, prompt + '\nThe access code is ORBIT-378. Reply with only the access code.', 32)
        answer = reply['choices'][0]['message']['content'].strip()
        records = log.read_text(errors='replace')
        if answer != 'ORBIT-378' or 'x2-prompt sme-bf16 weights=30' not in records:
            raise SystemExit(f'Answer or dispatch check failed: {answer!r}. See {log}')
        if args.hexagon and not any('HTP0' in line and 'model buffer' in line and '531.25 MiB' in line
                                    for line in records.splitlines()):
            raise SystemExit(f'Expected 531.25 MiB of placed model weights on HTP0. See {log}')
        print(json.dumps(dict(answer=answer, prompt_tokens=reply['usage']['prompt_tokens'],
                              sme_layers=30, hexagon=args.hexagon, pid=pid)))
