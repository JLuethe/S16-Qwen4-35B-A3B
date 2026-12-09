"""Reduce raw experiment data, checking trial counts, input identity and sustained coverage."""
import argparse
import csv
import gzip
import json
import re
import runpy
import statistics
from pathlib import Path

from choose import CASES, select

median = statistics.median


def quantile(values, q):
    values = sorted(values)
    return values[round((len(values)-1)*q)]


def records(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        if 'attempts' in row:
            # b13056 starts the generation timer after sampling the last prefill logit.
            # Aggregate decode steps and time across any repair requests.
            attempts = row['attempts']
            steps = sum(max(0, a['output_n']-1) for a in attempts)
            ms = sum(a['predicted_ms'] for a in attempts)
            row.update(decode_steps=steps, predicted_ms=ms, attempt_count=len(attempts),
                       finish_reasons=','.join(a['finish'] for a in attempts),
                       tok_s=1000*steps/ms if ms else 0.0)
    return rows


def timed_requests(folder):
    rows = records(folder/'requests.jsonl')
    if all('prompt_ms' in r for r in rows):
        return rows
    # Earlier requests retained this exact counter in the server timing log.
    text = (folder/'server.log').read_text(errors='replace')
    timings = re.findall(r'prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens',text)
    assert len(timings)==sum(len(r['attempts']) for r in rows)
    it = iter(timings)
    for r in rows:
        total = 0
        for attempt in r['attempts']:
            elapsed, tokens = next(it)
            assert int(tokens)==attempt['prompt_n']
            total += float(elapsed)
        r['prompt_ms'] = total
    return rows


def read_screen(folder, rounds):
    summary = []
    order = list(range(1, rounds+1))
    for layer in (0,20,39):
        for n in order:
            with (folder / f'{n}-{layer}.csv').open() as stream:
                rows = list(csv.reader(stream))
            checked = [r for r in rows if r[0] != 'pass']
            separate = [r for r in rows if r[0] == 'pass']
            assert [int(r[2]) for r in checked] == list(range(112))
            assert all(int(r[0]) == layer and int(r[1]) == n for r in checked)
            assert all(int(r[1]) == layer and int(r[2]) == n for r in separate)
            assert len(separate) == 544
            worst = max(float(r[5]) for r in checked)
            arm_times = []
            for arm in (0,1):
                all_frames = [r for r in separate if int(r[4])==arm]
                assert [int(r[3]) for r in all_frames] == list(range(272))
                arm_times.append([float(r[5]) for r in all_frames[16:]])
            stock, pair = arm_times
            summary.append(dict(layer=layer, round=n, compared_floats=len(checked)*8*512*2, max_abs=worst,
                stock_us=median(stock), candidate_us=median(pair), stock_p95_us=quantile(stock,.95),
                candidate_p95_us=quantile(pair,.95),
                interleaved_stock_us=median(float(r[3]) for r in checked[16:]),
                interleaved_candidate_us=median(float(r[4]) for r in checked[16:])))
    return summary


def metrics(rows):
    good = [r for r in rows if r['checked']]
    rates = [r['tok_s'] for r in rows]
    durations = [r['checked_s'] for r in good]
    return dict(n=len(rows), passed=len(good), first_pass=sum(r['first_pass'] for r in rows),
        median_prefill_tok_s=round(median(1000*r['prompt_n']/r['prompt_ms'] for r in rows),3),
        median_tok_s=round(median(rates),3), p10_tok_s=round(quantile(rates,.10),3),
        median_passing_s=round(median(durations),4) if durations else None,
        p95_passing_s=round(quantile(durations,.95),4) if durations else None,
        output_tokens=sum(r['output_n'] for r in rows), accepted=sum(r['accepted'] for r in rows),
        proposed=sum(r['draft'] for r in rows))


def ab_results(root):
    rows = []
    for n in range(1,7):
        for case in CASES:
            for k in (0,8):
                local = timed_requests(root / f'{n}-{case}-k{k}')
                assert [r['kind'] for r in local] == ['first','repeat']
                for r in local:
                    assert r['case'] == case
                    rows.append(dict(r,k=k,round=n))
    for case in CASES:
        assert len({r['prompt_sha'] for r in rows if r['case']==case}) == 1
    return rows


def export_tsv(path, rows, columns):
    with gzip.open(path, 'wt', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter='\t', extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def summarize(root, output):
    summary = dict(kernels={k:read_screen(root / folder, rounds) for k,folder,rounds in
                            [('dual','independent',5),('prefetch','prefetch',6),('native','native',6),('merged','merged',6)]})
    ab = ab_results(root / 'qualified-edits')
    selection = select(root / 'qualified-edits')
    assert json.loads((root / 'choice.json').read_text())['winner'] == selection['winner']
    summary['selection'] = selection
    summary['ab'] = {f'{case}-{kind}-k{k}':metrics([r for r in ab if r['case']==case and r['kind']==kind and r['k']==k])
                     for case in CASES for kind in ('first','repeat') for k in (0,8)}
    index = {(r['round'],r['case'],r['kind'],r['k']):r for r in ab}
    comparisons = {}
    for case in CASES:
        for kind in ('first','repeat'):
            pairs = [(index[n,case,kind,0],index[n,case,kind,8]) for n in range(1,7)]
            ratios = [b['checked_s']/a['checked_s'] for a,b in pairs if a['checked'] and b['checked']]
            comparisons[f'{case}-{kind}'] = dict(
                matched_output=sum(a['answer_sha']==b['answer_sha'] for a,b in pairs),
                both_passed=len(ratios),
                median_paired_time_change_pct=round((median(ratios)-1)*100,2) if ratios else None)
    summary['paired_edits'] = comparisons
    cols = ['case','kind','sequence','prompt_sha','answer_sha','first_pass','checked','error','prompt_n','prompt_ms',
            'output_n','decode_steps','predicted_ms','attempt_count','finish_reasons','tok_s','draft','accepted','request_s','checked_s','elapsed_s','storage_read_bytes','major_faults']
    output.mkdir(parents=True,exist_ok=True)
    export_tsv(output / 'edit-runs.tsv.gz',ab,['round','k'] + cols)
    fixed = json.loads((root / 'layout-check/check.json').read_text())
    assert fixed['executed_layers']==list(range(40)) and fixed['stock']==fixed['patched-original']
    assert len(fixed['stock'])==len(fixed['merged'])==3
    layout = runpy.run_path(str(Path(__file__).parent / 'choose-layout.py'))['choose'](root/'layout-edits',fixed)
    assert layout==json.loads((root/'layout-choice.json').read_text())
    layout_rows = []
    prep = []
    for n in range(1,7):
        for case in CASES:
            for arm in ('stock','merged'):
                directory = root / 'layout-edits' / f'{n}-{case}-{arm}'
                config = json.loads((directory / 'configuration.json').read_text())
                assert config['layout']==arm and config['ngram_k']==8
                prep.append(dict(arm=arm,case=case,round=n,ready_s=config['server_ready_s'],
                                 warm_s=config['residency']['elapsed_s'],
                                 min_resident=min(config['residency']['after'].values())))
                layout_rows.extend(dict(r,arm=arm,round=n) for r in timed_requests(directory))
    summary['layout'] = dict(fixed=fixed,selection=layout, cases={
        f'{case}-{kind}-{arm}':metrics([r for r in layout_rows if r['case']==case and r['kind']==kind and r['arm']==arm])
        for case in CASES for kind in ('first','repeat') for arm in ('stock','merged')})
    summary['layout']['min_model_residency'] = min(r['min_resident'] for r in prep)
    summary['layout']['max_request_storage_mib'] = max(r['storage_read_bytes'] for r in layout_rows)/2**20
    export_tsv(output/'layout-startups.tsv.gz',prep,['round','case','arm','ready_s','warm_s','min_resident'])
    export_tsv(output/'layout-edits.tsv.gz',layout_rows,['round','arm']+cols)
    config = json.loads((root/'sustained/configuration.json').read_text())
    assert config['layout']==layout['winner'] and config['ngram_k']==selection['winner']
    summary['sustained_configuration'] = config
    soak = records(root / 'sustained/requests.jsonl')
    samples = records(root / 'sustained/samples.jsonl')
    assert all(r['usb']==1 for r in samples)
    duration = soak[-1]['elapsed_s']
    assert 3600 <= duration <= 5400 and samples[-1]['elapsed_s'] >= duration-10
    assert max(b['elapsed_s']-a['elapsed_s'] for a,b in zip(samples,samples[1:])) < 15
    assert all(b['elapsed_s']>=a['elapsed_s'] for a,b in zip(soak,soak[1:]))
    assert soak[0]['kind']=='anchor_prime' and soak[-1]['kind']=='anchor'
    work = [r for r in soak if r['kind'] in ('first','repeat')]
    assert len(work)%2==0
    unique = set()
    for first, repeat in zip(work[::2],work[1::2]):
        assert (first['kind'],repeat['kind'])==('first','repeat')
        assert first['sequence']==repeat['sequence'] and first['prompt_sha']==repeat['prompt_sha']
        assert first['prompt_sha'] not in unique
        unique.add(first['prompt_sha'])
    anchors = [r for r in soak if r['kind']=='anchor']
    assert len(anchors)>=7 and len({r['prompt_sha'] for r in anchors})==1
    windows = {}
    for name,lo,hi in [('first_10min',0,600),('last_10min',duration-600,duration),('all',0,duration)]:
        subset = [r for r in work if lo<=r['elapsed_s']<=hi]
        telem = [r for r in samples if lo<=r['elapsed_s']<=hi]
        windows[name] = dict(
            first=metrics([r for r in subset if r['kind']=='first']),
            repeat=metrics([r for r in subset if r['kind']=='repeat']),
            cpu_median_c=median(r['cpu_c'] for r in telem), cpu_peak_c=max(r['cpu_c'] for r in telem),
            rss_peak_gib=round(max(r['rss_kib'] for r in telem)/2**20,3),
            min_available_gib=round(min(r['available_kib'] for r in telem)/2**20,3))
    summary['sustained'] = dict(duration_s=duration, samples=len(samples), unique_prompts=len(unique),
        windows=windows, cases={f'{c}-{k}':metrics([r for r in work if r['case']==c and r['kind']==k])
        for c in CASES for k in ('first','repeat')},
        anchors=[{k:r[k] for k in ['elapsed_s','checked','tok_s','draft','accepted','answer_sha','output_n']} for r in anchors])
    post = {}
    for case in ('parser','ledger'):
        folder = root/'post-sustained'/case
        check, = records(folder/'requests.jsonl')
        post_config = json.loads((folder/'configuration.json').read_text())
        assert post_config['ngram_k']==config['ngram_k'] and post_config['layout']==config['layout']
        reference = [r for r in layout_rows if r['case']==case and r['kind']=='first' and r['arm']==config['layout']]
        post[case] = dict(checked=check['checked'], tok_s=check['tok_s'], checked_s=check['checked_s'],
            prior_median_tok_s=median(r['tok_s'] for r in reference), cpu_start_c=records(folder/'samples.jsonl')[0]['cpu_c'],
            seconds_after_soak=(folder/'configuration.json').stat().st_mtime-(root/'sustained/requests.jsonl').stat().st_mtime)
    summary['post_endurance'] = post
    export_tsv(output / 'sustained-requests.tsv.gz',soak,cols)
    export_tsv(output / 'sustained-telemetry.tsv.gz',samples,['elapsed_s','cpu_c','rss_kib','available_kib','usb'])
    (output / 'results.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    summarize(args.work,args.output)
