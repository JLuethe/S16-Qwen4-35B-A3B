"""Score the split winner at the first differing step. Only compare shared histories."""
import csv
from pathlib import Path
import sys

import numpy as np


def sequences(folder, steps=5):
    if (folder/'exit').read_text().strip() != '0':
        raise ValueError(f'failed run {folder.name}')
    rows = {}
    for line in (folder/'out').read_text().splitlines():
        if line.startswith('sequence '):
            _, prompt, side, _, _, *ids = line.split()
            key = int(prompt), int(side)
            tokens = list(map(int, ids))
            if key in rows or len(tokens) != steps or not all(0 <= i < 248320 for i in tokens):
                raise ValueError(f'invalid sequence {key}')
            rows[key] = tokens
    if set(rows) != {(i, h) for i in range(4) for h in range(2)}:
        raise ValueError('expected four paired prompts')
    return rows


def vector(folder, prompt, side, step, winner):
    data = (folder/f'{prompt}-{side}-{step}.f32').read_bytes()
    v = np.frombuffer(data, dtype='<f4')
    if v.size != 248320 or not np.isfinite(v).all() or v.argmax() != winner:
        raise ValueError('invalid logits or greedy ID mismatch')
    return v


def compare(root, paired, live=False):
    split = sequences(paired)
    six = sequences(root/'cpu-logits-6-6')
    two = sequences(root/'cpu-logits-2-6')
    for i in range(4):
        cpu, alt = split[i, 0], split[i, 1]
        if cpu != six[i, 0] or cpu != six[i, 1] or two[i, 0] != two[i, 1]:
            raise ValueError('control sequences changed')
        for step, (a, b) in enumerate(zip(cpu, alt)):
            x = vector(root/'cpu-logits-6-6', i, 0, step, a)
            if live:
                baseline = vector(paired, i, 0, step, a)
                if x.tobytes() != baseline.tobytes():
                    raise ValueError('live CPU baseline drift')
                y = vector(paired, i, 1, step, b)
            if a == b:
                continue
            gap = float(x[a]) - float(x[b])
            rank = int(np.count_nonzero(x > x[b])) + 1
            # A change in winner requires a relative shift at least equal to the gap.
            yield (i, step, int(alt == two[i, 0]), rank, gap, gap/2,
                   float(y[b])-float(y[a]) if live else '',
                   float(np.max(np.abs(y.astype('f8')-x))) if live else '')
            break
        else:
            yield (i, 5, int(alt == two[i, 0]), '', '', '', '', '')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--live', type=Path, help='completed paired capture with both score sets')
    args = parser.parse_args()
    rows = list(compare(args.root, args.live or args.root/'qt-paired', args.live is not None))
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['prompt','prefix','matches_two_thread','split_id_cpu_rank','cpu_gap',
                  'min_peak_shift','split_gap','peak_shift'])
    out.writerows(rows)
