"""Benchmark three checked code edits and sustained first-seen/repeated variants."""
import argparse
import ast
import hashlib
import json
import os
import re
import runpy
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from residency import warm

HERE = Path(__file__).resolve().parent
harness = runpy.run_path(str(HERE.parent / 'coding-profile/measure.py'))
api = harness['api']
CASES = ('parser', 'refactor', 'ledger')
FIXTURES = HERE.parent / 'coding-profile/fixtures'
USB = Path('/sys/class/power_supply/qcom-battmgr-usb/online')
SENSOR = [p.with_name('temp') for p in Path('/sys/class/thermal').glob('thermal_zone*/type')
          if p.read_text().startswith('cpu-')]


def append(file, value):
    with file.open('a') as stream:
        stream.write(json.dumps(value, separators=(',', ':')) + '\n')


def variant(name, sequence, directory):
    """Vary the requested computation and public identifiers. The paired repeat reuses the full prompt."""
    files = {p.name: p.read_text() for p in (FIXTURES / name).iterdir() if p.is_file()}
    if sequence is not None:
        if name == 'parser':
            delimiter = [';', '|', ':', '/', '+', '='][sequence % 6]
            # Change string literals only. A failing assertion then displays the actual delimiter.
            tree = ast.parse(files['checks.py'])
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    node.value = node.value.replace(',', delimiter)
            files['checks.py'] = ast.unparse(tree) + '\n'
            files['tags.py'] = files['tags.py'].replace('split(",")', f'split({delimiter!r})')
            files['request.txt'] = (f"Change split_tags so {delimiter!r} separates tags. A backslash escapes "
                                    f"{delimiter!r} or a backslash. For any other escaped character keep both the backslash "
                                    "and the character. Preserve a final unpaired backslash. "
                                    "Strip whitespace and discard empty tags after parsing.")
            identifier = 'split_tags'
        elif name == 'refactor':
            divisor = sequence + 3
            for key in ('pricing.py', 'checks.py'):
                files[key] = re.sub(r'//\s*10\b', f'// {divisor}', files[key])
            files['request.txt'] += f" For premium customers the discount remains subtotal // {divisor}."
            files['checks.py'] += (f'\nfor n in ({divisor-1}, {divisor}, {divisor+1}):\n'
                                   f'    assert p.savings(n, True) == n // {divisor}\n')
            # The existing suite monkeypatches _discount last; exercise rounding first.
            boundary = files['checks.py'].index('p._discount=')
            tail = files['checks.py'].index('\nfor n in (', boundary)
            files['checks.py'] = files['checks.py'][:boundary] + files['checks.py'][tail:] + '\n' + files['checks.py'][boundary:tail]
            identifier = 'savings'
        else:
            minimum = -(sequence + 1)
            files['request.txt'] += f" In render only, omit totals below {minimum}. The balance function must still include them."
            files['checks.py'] = files['checks.py'].replace('assert render(iter(events)) == ["a:4", "b:1", "strasse x:1", "debt:-4"]',
                f'assert render(iter(events)) == ["a:4", "b:1", "strasse x:1"] + (["debt:-4"] if -4 >= {minimum} else [])')
            files['checks.py'] += f'\nassert render([("at", {minimum}), ("below", {minimum-1})]) == ["at:{minimum}"]\n'
            identifier = 'render'
        files = {k: re.sub(r'\b' + identifier + r'\b', f'{identifier}_{sequence}', v) for k, v in files.items()}
    for k, v in files.items():
        (directory / k).write_text(v)
    originals = {k: files[k] for k in sorted(files) if k.endswith('.py') and k != 'checks.py'}
    return files['request.txt'] + ('\nReturn one JSON object mapping each source filename to its full replacement text '
        'as a JSON string. No prose, tests, or extra files.\nCurrent files:\n') + json.dumps(originals)


def checked(port, case, prompt, *, json_object=False):
    start = time.monotonic()
    messages = [dict(role='user', content=prompt)]
    attempts = []
    response_options = {'response_format': {'type': 'json_object'}} if json_object else {}
    for attempt in range(2):
        reply = api['request'](port, '/v1/chat/completions', dict(model='qwen4-cpu', messages=messages,
            temperature=0, seed=42, max_tokens=1536, cache_prompt=False,
            chat_template_kwargs={'enable_thinking': False}, **response_options))
        answered = time.monotonic()
        choice = reply['choices'][0]
        text = choice['message']['content'].strip()
        error = ''
        diagnostic = ''
        try:
            files = json.loads(re.sub(r'^\x60{3}(?:json)?\s*|\s*\x60{3}$', '', text))
            harness['verify'](case, files, capture=True)
        except (ValueError, TypeError, subprocess.SubprocessError) as exc:
            error = type(exc).__name__
            diagnostic = getattr(exc, 'stderr', '') or str(exc)
            diagnostic = '\n'.join(diagnostic.splitlines()[-5:])[:700]
        timing = reply['timings']
        attempts.append(dict(error=error, answer_sha=hashlib.sha256(text.encode()).hexdigest(),
            prompt_ms=timing['prompt_ms'], predicted_ms=timing['predicted_ms'], output_n=timing['predicted_n'],
            prompt_n=timing['prompt_n'], draft=timing.get('draft_n',0),
            accepted=timing.get('draft_n_accepted',0), finish=choice['finish_reason']))
        if error:
            attempts[-1]['diagnostic'] = diagnostic
            attempts[-1]['failed_response'] = text
        if not error:
            break
        messages += [dict(role='assistant', content=text), dict(role='user', content=(
            "The executable checks failed. Correct the implementation. Return the same complete file mapping as JSON. "
            "Failure details:\n" + diagnostic))]
    elapsed = time.monotonic() - start
    output = sum(a['output_n'] for a in attempts)
    predicted_ms = sum(a['predicted_ms'] for a in attempts)
    decode_steps = sum(max(0, a['output_n']-1) for a in attempts)
    return dict(checked=not error, error=error, first_pass=not attempts[0]['error'],
                prompt_sha=hashlib.sha256(prompt.encode()).hexdigest(), answer_sha=attempts[-1]['answer_sha'],
                request_s=answered-start, checked_s=elapsed, attempts=attempts,
                prompt_n=sum(a['prompt_n'] for a in attempts), prompt_ms=sum(a['prompt_ms'] for a in attempts),
                output_n=output,
                tok_s=1000*decode_steps/predicted_ms if predicted_ms else 0.0, draft=sum(a['draft'] for a in attempts),
                accepted=sum(a['accepted'] for a in attempts))



def observe(pid, directory, stop, start):
    status = Path(f'/proc/{pid}/status')
    while not stop.is_set() and status.exists():
        try:
            text = status.read_text()
            rss = int(re.search(r'^VmRSS:\s+(\d+)', text, re.M)[1])
            avail = int(re.search(r'MemAvailable:\s+(\d+)', Path('/proc/meminfo').read_text())[1])
            temps = [int(f.read_text()) / 1000 for f in SENSOR]
            usb = int(USB.read_text())
            sample = dict(elapsed_s=time.monotonic()-start, rss_kib=rss, available_kib=avail,
                          cpu_c=max(temps), usb=usb)
            append(directory / 'samples.jsonl', sample)
            if not usb:
                os.kill(pid, 15)
                return
        except FileNotFoundError:
            return
        stop.wait(3)


def io_counters(pid):
    counters = dict(line.split(': ') for line in Path(f'/proc/{pid}/io').read_text().splitlines())
    # After the command field, offsets start at stat field 3. Major faults are field 12.
    fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    return int(counters['read_bytes']), int(fields[9])


def anchor(port, output, start, sequence):
    case = FIXTURES / 'parser'
    with tempfile.TemporaryDirectory() as td:
        prompt = variant('parser', None, Path(td))
    for kind in ('anchor_prime', 'anchor'):
        result = checked(port, case, prompt)
        result.update(case='parser', sequence=sequence, kind=kind, elapsed_s=time.monotonic()-start)
        append(output / 'requests.jsonl', result)


def experiment(args):
    args.output.mkdir(parents=True, exist_ok=False)
    if USB.read_text().strip() != '1':
        raise RuntimeError('USB supply offline')
    root = Path(os.environ['AI_ROOT'])
    env = {}
    if args.merged:
        env['X2_CPU_BIN'] = str(root / 'paired-layout/bin')
        env['X2_MODEL'] = str(root / 'paired-layout/model/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf')
    launching = time.monotonic()
    with api['server'](args.output / 'server.log', **env) as (port, pid):
        startup_s = time.monotonic()-launching
        maps = Path(f'/proc/{pid}/maps').read_text()
        expected = Path(env.get('X2_CPU_BIN', root / 'dec07-mtp-update/build/bin'))
        if args.merged and env['X2_MODEL'] not in maps:
            raise RuntimeError('Expected merged shard in the server mapping')
        if not any(str((expected / 'libllama.so').resolve()) in l for l in maps.splitlines()):
            raise RuntimeError('Unexpected model library mapping')
        shard_dir = root / ('paired-layout/model' if args.merged else 'models/UD-IQ4_XS')
        shards = sorted(shard_dir.glob('*.gguf'))
        if len(shards) != 2 or not all(str(p.resolve()) in maps for p in shards):
            raise RuntimeError('Expected both pinned shards in the server memory map')
        with (expected / 'libllama.so').open('rb') as f:
            library_hash = hashlib.file_digest(f, 'sha256').hexdigest()
        config = dict(layout='merged' if args.merged else 'stock', ngram_k=int(os.environ.get('X2_NGRAM_K',8)),
                      server_ready_s=startup_s, shards=[p.name for p in shards], library_sha256=library_hash,
                      cpus=sorted(os.sched_getaffinity(pid)), power_profile=subprocess.check_output(
                          ['powerprofilesctl','get'],text=True).strip())
        if args.variant is not None:
            config.update(variant=args.variant, json_object=args.json_object)
        if args.warm_files or args.minutes:
            config['residency'] = warm(shards)
        (args.output / 'configuration.json').write_text(json.dumps(config,indent=2)+'\n')
        start = time.monotonic()
        stop = threading.Event()
        monitor = threading.Thread(target=observe, args=(pid, args.output, stop, start), daemon=True)
        monitor.start()
        try:
            sequence = 0
            next_anchor = 0
            while True:
                if args.minutes and time.monotonic()-start >= next_anchor:
                    anchor(port, args.output, start, sequence)
                    next_anchor += 600
                name = CASES[sequence % len(CASES)] if args.minutes else args.case
                with tempfile.TemporaryDirectory() as td:
                    case = Path(td)
                    prompt = variant(name, sequence // len(CASES) if args.minutes else args.variant, case)
                    for kind in (('first','repeat') if args.minutes or args.repeat else ('fresh',)):
                        if USB.read_text().strip() != '1':
                            raise RuntimeError('USB supply offline')
                        before = io_counters(pid)
                        result = checked(port, case, prompt, json_object=args.json_object)
                        after = io_counters(pid)
                        result.update(storage_read_bytes=after[0]-before[0], major_faults=after[1]-before[1])
                        result.update(case=name, sequence=sequence, kind=kind, elapsed_s=time.monotonic()-start)
                        append(args.output / 'requests.jsonl', result)
                sequence += 1
                if not args.minutes or time.monotonic()-start >= args.minutes*60:
                    break
            if args.minutes:
                anchor(port, args.output, start, sequence)
        finally:
            stop.set()
            monitor.join()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--case', choices=CASES)
    mode.add_argument('--minutes', type=int, choices=range(1, 91))
    parser.add_argument('--warm-files', action='store_true', help='touch missing GGUF pages before timing')
    parser.add_argument('--merged', action='store_true', help='use the separate merged model and corrected Qwen4 build')
    parser.add_argument('--repeat', action='store_true', help='repeat the exact case in the same server')
    parser.add_argument('--variant', type=int, help='use this numbered variant of a single case')
    parser.add_argument('--json-object', action='store_true', help='request a JSON object on the first and repair attempts')
    args = parser.parse_args()
    if args.minutes and (args.variant is not None or args.json_object):
        parser.error('--variant and --json-object apply to single cases')
    experiment(args)
