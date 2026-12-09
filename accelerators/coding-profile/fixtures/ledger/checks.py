from names import canonical
from stock import balance
from report import render

assert canonical(" Straße\t X ") == "strasse x"
events = [(" Straße  X", 3), ("STRASSE X", -2), ("   ", 12), (" b ", 1),
          ("Gone", 2), ("Gone", -2), ("Debt", -4), ("A", 4)]
before = events.copy()
assert balance(iter(events)) == {"strasse x": 1, "b": 1, "debt": -4, "a": 4}
assert render(iter(events)) == ["a:4", "b:1", "strasse x:1", "debt:-4"]
assert render(iter(())) == []
assert events == before
