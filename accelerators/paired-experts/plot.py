"""Plot the public, reduced request and telemetry files. Requires matplotlib."""
import csv
import gzip
import os
import platform
import statistics
import sys
from collections import defaultdict
from pathlib import Path

# A NumPy wheel dispatched its double-precision SME GEMM to an unsupported
# instruction on this Zenbook. Baseline ARMv8 is ample for plotting.
if platform.machine() == 'aarch64':
    os.environ.setdefault('OPENBLAS_CORETYPE', 'ARMV8')
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):
    with gzip.open(path, 'rt') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def bins(rows, field, minutes, scale=1):
    groups = defaultdict(list)
    for row in rows:
        group = int(float(row['elapsed_s']) / (60 * minutes))
        groups[group].append((float(row['elapsed_s']) / 60, float(row[field]) / scale))
    points = [(statistics.mean(x for x, _ in g), statistics.median(y for _, y in g))
              for _, g in sorted(groups.items())]
    return list(zip(*points))


def plot(folder):
    requests = read(folder / 'sustained-requests.tsv.gz')
    thermal = read(folder / 'sustained-telemetry.tsv.gz')
    fig, (speed,temp,rss) = plt.subplots(3, 1, sharex=True, figsize=(9, 6.8),
        gridspec_kw={'height_ratios':[2.1,1,1]}, layout='constrained')
    for kind,label,color in [('first','First presentation','#045a8d'),('repeat','Exact repeat','#ae4a09')]:
        rows=[r for r in requests if r['kind']==kind]
        speed.plot(*bins(rows,'tok_s',5), marker='o', markersize=4, color=color, label=label)
    anchor=[r for r in requests if r['kind']=='anchor']
    speed.scatter([float(r['elapsed_s'])/60 for r in anchor], [float(r['tok_s']) for r in anchor],
                  marker='D', s=22, color='#28333e', label='Fixed, primed parser')
    speed.set_ylabel('Output tokens/s')
    speed.legend(frameon=False,ncol=3,loc='best',fontsize=9)
    temp.plot(*bins(thermal,'cpu_c',1), color='#b52936')
    temp.set_ylabel('Hottest CPU\nsensor (°C)')
    rss.plot(*bins(thermal,'rss_kib',1,2**20),color='#25644b')
    rss.set_ylabel('Server RSS\n(GiB)')
    rss.set_xlabel('Minutes since server became ready')
    rss.set_xlim(left=0)
    for ax in (speed,temp,rss):
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', alpha=.25)
    fig.suptitle('Sustained local Qwen4 coding on the Zenbook A16', fontweight='bold')
    speed.set_title('Five-minute request medians and one-minute telemetry medians', fontsize=10,loc='left')
    fig.savefig(folder / 'sustained.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    plot(Path(sys.argv[1]))
