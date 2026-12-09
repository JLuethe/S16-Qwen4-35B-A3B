"""Compare checked coding with prompt-only JSON and llama.cpp JSON-object sampling."""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import report

HERE = Path(__file__).resolve().parent
# Three observed failures followed by three new variants, selected before the test.
CASES = [('refactor', 4), ('parser', 22), ('refactor', 8), ('ledger', 201),
         ('parser', 202), ('refactor', 203)]


def run(out):
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for round_id in (1, 2):
        for index, (case, variant) in enumerate(CASES):
            arms = ('plain', 'json')
            if (index + round_id) % 2 == 0:
                arms = arms[::-1]
            pair = []
            for arm in arms:
                dest = out / f'{round_id}-{case}-{variant}-{arm}'
                command = [sys.executable, str(HERE/'coding.py'), str(dest), '--case', case,
                           '--variant', str(variant), '--warm-files']
                if arm == 'json':
                    command.append('--json-object')
                if not (dest/'requests.jsonl').exists():
                    subprocess.run(command, env=dict(os.environ, X2_NGRAM_K='8'), check=True)
                config = json.loads((dest/'configuration.json').read_text())
                assert config['ngram_k'] == 8 and config['layout'] == 'stock'
                assert config['json_object'] == (arm == 'json') and config['variant'] == variant
                row, = report.records(dest/'requests.jsonl')
                assert row['case'] == case and row['kind'] == 'fresh'
                pair.append(row['prompt_sha'])
                rows.append(dict(round=round_id, group='observed' if index < 3 else 'new',
                                 case=case, variant=variant, arm=arm, prompt_sha=row['prompt_sha'],
                                 answer_sha=row['answer_sha'], first_error=row['attempts'][0]['error'],
                                 final_error=row['error'], first_pass=row['first_pass'], checked=row['checked'],
                                 attempts=row['attempt_count'], elapsed_s=round(row['checked_s'], 4),
                                 decode_tok_s=round(row['tok_s'], 3), read_bytes=row['storage_read_bytes'],
                                 accepted=row['accepted'], proposed=row['draft']))
            assert pair[0] == pair[1]
    with (out/'format-results.tsv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    run(parser.parse_args().output)
