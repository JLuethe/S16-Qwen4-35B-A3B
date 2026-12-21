"""Decompose prefill membership changes and order-only changes in verified mask 10."""
from pathlib import Path
import csv
import sys
import contextlib
from split_routes import compare
from split_validation import validate


def changes(root,archive):
    case=root/'route-10'
    if any(row[3]!=16 for row in validate(root,archive,10,16)):
        raise ValueError('generation mismatch')
    with contextlib.redirect_stdout(sys.stderr):
        compare(case,root/'extended-10')
    routes={}
    for line in (case/'out').read_text().splitlines():
        if line.startswith('route '):
            i,h,l,p,*ids=map(int,line.split()[1:])
            routes[i,h,l,p]=ids
    for i in range(4):
        for p in range(16):
            last=40 if p==15 else 39
            prior=False
            for layer in range(last):
                a,b=[routes[i,h,layer,p] for h in range(2)]
                removed=set(a)-set(b)
                if p<12:
                    if a!=b:
                        raise ValueError('prefix order drift')
                    continue
                yield [i,layer,p,int(a!=b),int(bool(removed)),len(removed),int(prior),
                       sum(x!=y for x,y in zip(a,b)),sum(x in removed for x in a[:4])]
                prior=bool(removed)


if __name__=='__main__':
    rows=list(changes(*map(Path,sys.argv[1:])))
    if len(rows)!=628 or sum(r[4] for r in rows)!=166:
        raise ValueError('different fixture')
    for label,group in [('all',rows),('early',[r for r in rows if r[1]<10]),
                        ('late',[r for r in rows if r[1]>=30]),
                        ('prior',[r for r in rows if r[6]]),
                        ('other',[r for r in rows if not r[6] and r[1]])]:
        print(label,len(group),'ordered, sets, swaps, single swap, first four',
              *(sum(r[j] for r in group) for j in (3,4,5)),
              sum(r[5]==1 for r in group),sum(r[8] for r in group),file=sys.stderr)
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('prompt layer position order_or_set membership replacements prior_membership different_slots removed_first_four'.split())
    out.writerows(rows)
