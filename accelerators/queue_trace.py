"""Validate a ticket log from multi-host and multi-worker using their common monotonic clock."""
import csv
import math
from pathlib import Path
import sys


def entries(path, tag, width):
    rows = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts or parts[0] != tag:
            continue
        ticket = int(parts[1])
        values = list(map(float, parts[2:]))
        if ticket < 0 or ticket in rows or len(values) != width or not all(map(math.isfinite,values)):
            raise ValueError('invalid ticket or timestamps')
        rows[ticket] = values
    return rows


def durations(host, worker):
    if not host or host.keys() != worker.keys():
        raise ValueError('missing host or worker events')
    release = [0,0]
    for ticket in sorted(host):
        layer, start, copied, queued, cpu, ack, consumed = host[ticket]
        received, uploaded, dispatched, ready, downloaded = worker[ticket]
        # Receiver may run before the host send syscall returns.
        if not (release[ticket%2] <= start <= copied <= queued <= cpu <= ack <= consumed
                and copied <= received <= uploaded <= dispatched <= ready <= downloaded <= ack):
            raise ValueError('slot reuse or timestamp order')
        release[ticket%2] = consumed
        yield (ticket,int(layer),copied-start,queued-copied,received-copied,uploaded-received,
               dispatched-uploaded,ready-dispatched,downloaded-ready,cpu-queued,ack-cpu,
               consumed-ack,consumed-start)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    if (root/'exit').read_text().strip() != '0':
        raise SystemExit('incomplete case')
    w = csv.writer(sys.stdout,lineterminator='\n')
    w.writerow('ticket layer stage_us send_us receive_from_copy_us upload_us submit_us wait_device_us download_us cpu_interval_us exposed_wait_us install_us wall_us'.split())
    w.writerows(durations(entries(root/'out','host_us',7),entries(root/'log','worker_ticket',5)))
