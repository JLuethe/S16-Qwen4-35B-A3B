"""Choose a verified drafting setting after the complete alternating edit experiment."""
import json
import statistics
import sys
from pathlib import Path

CASES = ('parser','refactor','ledger')


def select(root):
    arms = {}
    for k in (0,8):
        times = []
        passed = first = 0
        for case in CASES:
            for kind in ('first','repeat'):
                good = []
                for round_id in range(1,7):
                    file = root / f'{round_id}-{case}-k{k}' / 'requests.jsonl'
                    pair = [json.loads(line) for line in file.read_text().splitlines()]
                    if [r['kind'] for r in pair] != ['first','repeat']:
                        raise ValueError(f'Incomplete pair: {file}')
                    r = next(r for r in pair if r['kind']==kind)
                    passed += r['checked']
                    first += r['first_pass']
                    if r['checked']:
                        good.append(r['checked_s'])
                if good:
                    times.append(statistics.median(good))
        arms[k] = dict(passed=passed, first_pass=first, case_kind_median_sum_s=sum(times))
    # Prioritize verified answers, then first-attempt passes, then elapsed time.
    winner = max(arms, key=lambda k: (arms[k]['passed'], arms[k]['first_pass'], -arms[k]['case_kind_median_sum_s']))
    return dict(winner=winner, arms=arms)


if __name__ == '__main__':
    print(json.dumps(select(Path(sys.argv[1])), indent=2))
