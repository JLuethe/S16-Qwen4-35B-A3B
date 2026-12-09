from tags import split_tags as f
assert f(' a, ,bob,')==['a','bob']
assert f(r'one\,two,three')==['one,two','three']
assert f(r'x\\,y')==['x\\','y']
assert f(r'bad\x,ok')==[r'bad\x','ok']
assert f('end\\')==['end\\']
assert f(r' \, ,z')==[',','z']
