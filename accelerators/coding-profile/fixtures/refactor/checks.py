import pricing as p
for n in (0,1,9,10,59,100):
    for premium in (False,True):
        d=n//10 if premium else 0
        assert p.quote(n,premium)==n-d and p.savings(n,premium)==d
for f in (p.quote,p.savings):
    try: f(-1)
    except ValueError as e: assert str(e)=="subtotal"
    else: raise AssertionError("missing validation")
p._discount=lambda *a,**k: 7
assert p.quote(80)==73 and p.savings(80)==7
