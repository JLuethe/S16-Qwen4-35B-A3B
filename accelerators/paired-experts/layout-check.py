"""Check fixed token sequences and trace actual gate/up dispatch on the experimental layout."""
import argparse
import hashlib
import json
import os
import re
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
api = runpy.run_path(str(HERE.parent / 'x2-kernels/document_check.py'))
PROMPTS = [
    'Write a Python function that compresses a sorted list of integers into ranges.\n',
    'Explain why a library might sort returned books by shelf before opening.\n',
    'The overnight order number is COBALT-619.\n' + 'The inventory contains blue folders.\n' * 40
    + 'Give the order number and explain where it was found.\n',
]


def check(out):
    root = Path(os.environ['AI_ROOT'])
    out.mkdir(parents=True, exist_ok=False)
    results = {}
    for arm in ('stock','patched-original','merged','trace'):
        env = dict(X2_NGRAM_K='0')
        if arm != 'stock':
            env['X2_CPU_BIN'] = str(root / 'paired-layout/bin')
        if arm in ('merged','trace'):
            env['X2_MODEL'] = str(root / 'paired-layout/model/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf')
        if arm=='trace':
            stage = (out / 'diagnostic').resolve()
            stage.mkdir()
            for file in (root / 'paired-layout/bin').iterdir():
                lib = root / 'coding-profile/build/bin' / file.name if file.name.startswith('libggml-cpu.so') else file
                (stage / file.name).symlink_to(lib.resolve(strict=True))
            env.update(X2_CPU_BIN=str(stage), QWEN_GRAPH_TRACE='1')
        log = out / f'{arm}.log'
        with api['server'](log, **env) as (port,pid):
            maps = Path(f'/proc/{pid}/maps').read_text()
            for key in ('X2_MODEL','X2_CPU_BIN'):
                if key in env:
                    file = Path(env[key]) if key=='X2_MODEL' else Path(env[key]) / 'libllama.so'
                    if str(file.resolve()) not in maps:
                        raise RuntimeError(f'{arm}: unexpected {key} mapping')
            hashes = []
            for prompt in PROMPTS[:1] if arm=='trace' else PROMPTS:
                reply = api['request'](port, '/completion', dict(prompt=prompt, temperature=0, seed=42,
                    n_predict=64, ignore_eos=True, cache_prompt=False, return_tokens=True))
                tokens = reply['tokens']
                if len(tokens)!=64:
                    raise RuntimeError('Expected 64 generated token IDs')
                hashes.append(hashlib.sha256(json.dumps(tokens).encode()).hexdigest())
        results[arm] = hashes
        if arm=='trace':
            txt = log.read_text(errors='replace')
            layers = sorted(set(map(int,re.findall(r'^QNODE\t\d+\tMUL_MAT_ID\tblk\.(\d+)\.ffn_gate_up_exps\.weight\t',txt,re.M))))
            if layers!=list(range(40)):
                raise RuntimeError(f'Unexpected merged placement: {layers}')
            results['executed_layers'] = layers
        (out / 'check.json').write_text(json.dumps(results,indent=2)+'\n')
    if results['stock']!=results['patched-original']:
        raise RuntimeError('Patched control changed fixed token IDs')
    return results


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    print(json.dumps(check(p.parse_args().output),indent=2))
