"""Select the production layout on checked quality and paired full-request timings."""
import json
import statistics
import sys
from pathlib import Path
from choose import CASES


def choose(root, fixed):
    timings = {}
    passes = {k:0 for k in ('stock','merged')}
    first = passes.copy()
    for case in CASES:
        groups = {k:[] for k in ('first','repeat')}
        for n in range(1,7):
            arms = {}
            for arm in passes:
                file = root / f'{n}-{case}-{arm}/requests.jsonl'
                rows = [json.loads(l) for l in file.read_text().splitlines()]
                if [r['kind'] for r in rows]!=['first','repeat']:
                    raise ValueError(f'Incomplete run: {file}')
                passes[arm] += sum(r['checked'] for r in rows)
                first[arm] += sum(r['first_pass'] for r in rows)
                arms[arm] = rows
            for a,b in zip(arms['stock'],arms['merged']):
                if a['prompt_sha']!=b['prompt_sha']:
                    raise ValueError('Unmatched inputs')
                if a['checked'] and b['checked']:
                    groups[a['kind']].append(b['checked_s']/a['checked_s'])
        for k,ratios in groups.items():
            timings[f'{case}-{k}'] = 100*(statistics.median(ratios)-1) if ratios else None
    # Require a reproducible end-to-end reason to replace an established, smaller installation.
    quality = passes['merged']>=passes['stock'] and first['merged']>=first['stock']
    parity = fixed['stock']==fixed['merged']
    changes = [v for v in timings.values() if v is not None]
    fresh = [v for k,v in timings.items() if k.endswith('-first') and v is not None]
    faster = len(changes)==6 and statistics.median(changes) <= -2 and max(fresh)<=2
    return dict(winner='merged' if quality and parity and faster else 'stock', passes=passes,
                first_pass=first, fixed_parity=parity, median_paired_change_pct=timings)


if __name__=='__main__':
    print(json.dumps(choose(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())),indent=2))
