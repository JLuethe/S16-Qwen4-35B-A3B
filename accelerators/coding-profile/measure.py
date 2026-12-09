"""Profile checked, fresh coding requests on the CPU document launcher."""
import argparse
import collections
import hashlib
import json
import os
import re
import runpy
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
api = runpy.run_path(str(HERE.parent / 'x2-kernels/document_check.py'))


def verify(case, files, *, capture=False):
    originals = {p.name for p in case.glob('*.py') if p.name != 'checks.py'}
    if not isinstance(files, dict) or set(files) != originals:
        raise ValueError('Unexpected replacement files')
    with tempfile.TemporaryDirectory() as td:
        for name, text in files.items():
            (Path(td) / name).write_text(text)
        shutil.copy(case / 'checks.py', td)
        subprocess.run([
            'prlimit', '--cpu=4', '--as=268435456', '--fsize=1048576', '--', 'bwrap',
            '--unshare-all', '--die-with-parent', '--clearenv', '--ro-bind', '/usr', '/usr',
            '--symlink', 'usr/lib', '/lib', '--symlink', 'usr/bin', '/bin', '--proc', '/proc',
            '--dev', '/dev', '--tmpfs', '/tmp', '--ro-bind', td, '/case', '--chdir', '/case',
            '/usr/bin/prlimit', '--nproc=4', '--', '/usr/bin/python', '-I', '-B', '-c',
            'import sys,runpy;sys.path.insert(0,"/case");runpy.run_path("/case/checks.py",run_name="__main__")'
        ], check=True, timeout=8, capture_output=capture, text=True)


def summarize(log, prompt_tokens):
    groups = []
    current_graph = None
    for line in log.splitlines():
        fields = line.split('\t')
        if fields[0] == 'QGRAPH':
            graph, width, ns = map(int, fields[1:])
            current_graph = graph
            groups.append((width, ns, collections.Counter()))
        elif fields[0] == 'QNODE':
            _, graph, op, src, ns = fields
            name = re.sub(r'^blk\.\d+\.', '', src)
            group = f'{op} {name}' if op in ('MUL_MAT', 'MUL_MAT_ID') else op
            if int(graph) != current_graph:
                raise ValueError("Node record outside its graph")
            groups[-1][2][group] += int(ns)
    if not groups:
        raise ValueError('No Qwen graph timing found')
    # The chat template can split a short prompt into several graph submissions.
    consumed = 0
    prompt_widths = []
    for width, _, _ in groups:
        prompt_widths.append(width)
        consumed += width
        if consumed >= prompt_tokens:
            break
    if consumed != prompt_tokens:
        raise ValueError(f'Prompt graph widths {prompt_widths} differ from {prompt_tokens} tokens')
    decode = groups[len(prompt_widths):]
    widths = collections.Counter(w for w, _, _ in decode)
    result = dict(prefill_graph_widths=prompt_widths, generation_graph_widths=dict(sorted(widths.items())))
    for key, mode in [('single', lambda w: w == 1), ('batch', lambda w: w > 1)]:
        graphs = [(t, ops) for w, t, ops in decode if mode(w)]
        samples = [(t, ops) for t, ops in graphs if ops]
        totals = collections.Counter()
        for _, ops in samples:
            totals.update(ops)
        result[key] = dict(graphs=len(graphs), graph_ms=sum(t for t, _ in graphs) / 1e6,
                           sampled=len(samples), sampled_graph_ms=sum(t for t, _ in samples) / 1e6,
                           operation_ms={k: round(v / 1e6, 3) for k, v in totals.most_common()})
    return result


def measure(case, traced, directory, root):
    env = dict(X2_CPU_BIN=str(root / 'coding-profile/build/bin'), QWEN_GRAPH_TRACE='1') if traced else {}
    sources = {p.name: p.read_text() for p in sorted(case.glob('*.py')) if p.name != 'checks.py'}
    prompt = (case / 'request.txt').read_text() + (
        '\nReturn one JSON object mapping each source filename to its full replacement text as a JSON string. '
        'No prose, tests, or extra files.\nCurrent files:\n') + json.dumps(sources)
    log = directory / 'server.log'
    with api['server'](log, **env) as (port, pid):
        mapped = Path(f'/proc/{pid}/maps').read_text()
        expected = root / ('coding-profile' if traced else 'dec07-mtp-update') / 'build/bin'
        if not any(str(expected / 'libggml-cpu.so') in line for line in mapped.splitlines()):
            raise RuntimeError('Unexpected CPU library in /proc/pid/maps')
        start = log.stat().st_size
        tick = time.monotonic()
        reply = api['chat'](port, prompt, 768)
        elapsed = time.monotonic() - tick
        text = reply['choices'][0]['message']['content'].strip()
        files = json.loads(re.sub(r'^\x60{3}(?:json)?\s*|\s*\x60{3}$', '', text))
        verify(case, files)
    result = dict(case=case.name, traced=traced, checked=True, elapsed_seconds=round(elapsed, 4),
                  sha256=hashlib.sha256(text.encode()).hexdigest(), timings=reply['timings'])
    if traced:
        with log.open('rb') as f:
            f.seek(start)
            result['profile'] = summarize(f.read().decode(errors='replace'), reply['timings']['prompt_n'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--rounds', type=int, default=2)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error('rounds must be positive')
    root = Path(os.environ.get('AI_ROOT', '~/local-ai/qwen4-cpu')).expanduser().resolve()
    for i in range(args.rounds):
        for case in ('parser', 'refactor'):
            for trace in ((False, True) if i % 2 == 0 else (True, False)):
                out = args.output / f'{case}-{i + 1}-{"trace" if trace else "control"}'
                out.mkdir(parents=True, exist_ok=False)
                result = measure(HERE / 'fixtures' / case, trace, out, root)
                (out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
                print(out.name, result['timings']['predicted_per_second'], flush=True)
