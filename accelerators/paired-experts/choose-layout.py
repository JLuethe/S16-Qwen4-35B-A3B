"""Select the production layout on checked quality and paired full-request timings."""
import json
import statistics
import sys
from pathlib import Path
from choose import CASES


def choose(root, fixed):
    timings = {}
    resident_timings = {}
    resident_pairs = {}
    equal_answers = {}
    passes = {k:0 for k in ('stock','merged')}
    first = passes.copy()
    for case in CASES:
        groups = {k:[] for k in ('first','repeat')}
        resident = {k:[] for k in groups}
        equality = {k:0 for k in groups}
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
                equality[a['kind']] += a['answer_sha'] == b['answer_sha']
                if a['checked'] and b['checked']:
                    ratio = b['checked_s']/a['checked_s']
                    groups[a['kind']].append(ratio)
                    if max(a['storage_read_bytes'],b['storage_read_bytes']) <= 64 * 2**20:
                        resident[a['kind']].append(ratio)
        for k,ratios in groups.items():
            name = f'{case}-{k}'
            timings[name] = 100*(statistics.median(ratios)-1) if ratios else None
            resident_pairs[name] = len(resident[k])
            equal_answers[name] = equality[k]
            resident_timings[name] = 100*(statistics.median(resident[k])-1) if resident[k] else None
    # Require a reproducible end-to-end reason to replace an established, smaller installation.
    quality = passes['merged']>=passes['stock'] and first['merged']>=first['stock']
    parity = fixed['stock']==fixed['merged']
    changes = [v for v in timings.values() if v is not None]
    fresh = [v for k,v in timings.items() if k.endswith('-first') and v is not None]
    resident_changes = [v for v in resident_timings.values() if v is not None]
    faster = (len(changes)==6 and statistics.median(changes) <= -2 and max(fresh)<=2
              and min(resident_pairs.values())>=3 and statistics.median(resident_changes)<=-2
              and max(resident_timings[k] for k in resident_timings if k.endswith('-first'))<=2)
    return dict(winner='merged' if quality and parity and faster else 'stock', passes=passes,
                first_pass=first, fixed_parity=parity, median_paired_change_pct=timings,
                low_io_pairs=resident_pairs, low_io_paired_change_pct=resident_timings, equal_answers=equal_answers)


if __name__=='__main__':
    print(json.dumps(choose(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())),indent=2))
