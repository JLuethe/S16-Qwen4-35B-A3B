"""Offline integration check using the CPU controls as a known divergent pair."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from split_margins import compare

root = Path(sys.argv[1])
with TemporaryDirectory() as name:
    d = Path(name)
    (d/'exit').write_text('0')
    lines = []
    for side, batch in enumerate([6, 2]):
        source = root/f'cpu-logits-{batch}-6'
        lines.extend(line for line in (source/'out').read_text().splitlines()
                     if line.startswith('sequence ') and int(line.split()[2]) == side)
        for path in source.glob(f'*-{side}-*.f32'):
            (d/path.name).symlink_to(path.resolve())
    (d/'out').write_text('\n'.join(lines))
    rows = list(compare(root, d, True))
    assert [r[1] for r in rows] == [1, 5, 2, 5]
    for r in rows:
        if r[1] < 5:
            assert r[6] >= 0 and 2*r[7] >= r[4]+r[6]
    (d/'0-1-1.f32').unlink()
    (d/'0-1-1.f32').write_bytes(b'bad')
    try:
        list(compare(root, d, True))
    except ValueError:
        print('CPU pair and corrupt capture checks passed')
    else:
        raise AssertionError('invalid capture accepted')
