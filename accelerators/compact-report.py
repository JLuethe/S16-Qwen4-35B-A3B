"""Summarize alternating full/serial versus compact/overlapped trials."""
import csv
import json
from pathlib import Path
import re
from statistics import median
import sys

root = Path(sys.argv[1])
out = {}
for device in ('cpu', 'htp'):
    for width in (4, 8, 16):
        key = f'{device}-1-{width}'
        assert (root/(key+'.ok')).is_file()
        err = (root/(key+'.err')).read_text(errors='replace')
        peak = float(re.search(r'Sampled peak ([\d.]+)', err)[1])
        with (root/(key+'.csv')).open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows)==60 and peak<75
        results = {'peak_c':peak}
        times = []
        for flag, mode in enumerate(('serial','compact_overlap')):
            selected = [r for r in rows if int(r['overlap'])==flag]
            assert [int(r['round']) for r in selected] == list(range(30))
            assert all(int(r['shape'])==1 and int(r['width'])==width for r in selected)
            if device=='htp':
                assert all(r['device']=='HTP0' and r['async_cap']=='1' for r in selected)
            size = (4 if flag else width)*(2048+12288)*4
            assert all(int(r['input_bytes'])+int(r['output_bytes'])==size for r in selected)
            results[mode] = {k:round(median(float(r[k]) for r in selected),3)
                             for k in ('total_us','read_us','wait_us','upload_us','cpu_us')}
            results[mode]['bytes'] = size
            times.append([float(r['total_us']) for r in selected])
        assert all(a['checksum']==b['checksum'] for a,b in zip(rows[::2],rows[1::2]))
        savings = [a-b for a,b in zip(*times)]
        results['paired_median_saved_us'] = round(median(savings),3)
        results['faster_pairs'] = sum(t>0 for t in savings)
        results['same_as_width_four'] = (root/(key+'.bin')).read_bytes()==(root/f'{device}-1-4.bin').read_bytes()
        out[key] = results
print(json.dumps(out,indent=2,allow_nan=False))
