import runpy
from pathlib import Path
import unittest

trace=runpy.run_path(str(Path(__file__).with_name('startup-trace.py')))

class TraceTests(unittest.TestCase):
    def test_time(self):
        self.assertEqual(trace['time_us']('1.02.003.004 I event'),62003004)
        with self.assertRaises(ValueError):
            trace['time_us']('0.60.001.000 I invalid')

    def test_match(self):
        row=dict(timings=dict(prompt_n=237,prompt_ms=1464.799),ttft=1.471315)
        text='prompt eval time = 1464.80 ms / 237 tokens\n'
        self.assertEqual(trace['join'](text,[row])[0]['residual_ms'],6.516)
        for log in ('',text*2,text.replace('237','238')):
            with self.assertRaises(ValueError):
                trace['join'](log,[row])

    def test_missing(self):
        with self.assertRaises(ValueError):
            trace['decode']('0.00.001.000 I load_model: loading model x')

if __name__=='__main__':
    unittest.main()
