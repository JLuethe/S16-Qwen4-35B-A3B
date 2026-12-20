import runpy
import struct
from pathlib import Path
import tempfile
import unittest

compare=runpy.run_path(str(Path(__file__).with_name('async-tail.py')))['compare']

class TestTail(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.d=Path(folder.name)
        self.n='htp-0-8'
        self.path=self.d/(self.n+'.bin')
        self.ref=struct.pack('<f',1.)*(2048*4)
        (self.d/'cpu-0-4.bin').write_bytes(self.ref)
        self.path.write_bytes(self.ref+bytes(len(self.ref)))
        (self.d/(self.n+'.err')).write_text('device 0: HTP0\nSampled peak 50.1 C')
        self.csv=self.d/(self.n+'.csv')
        self.csv.write_text('device,async_cap,shape,width,round,overlap,input_bytes,output_bytes,upload_us,submit_us,cpu_us,wait_us,read_us,total_us,checksum\n'
                            'HTP0,1,0,8,0,0,131072,65536,1,1,20,30,1,53,1\n'
                            'HTP0,1,0,8,0,1,131072,65536,1,1,20,10,1,33,1\n')

    def test_good(self):
        row=compare(self.d,self.n)
        self.assertEqual(row['median_saved_us'],20.)
        self.assertEqual(row['worst_nmse'],0)

    def test_invalid_output(self):
        for raw in (self.ref+self.ref,struct.pack('<f',float('nan'))+self.ref[4:]+bytes(len(self.ref))):
            self.path.write_bytes(raw)
            with self.assertRaises(ValueError):
                compare(self.d,self.n)

    def test_missing_pair(self):
        self.csv.write_text('\n'.join(self.csv.read_text().splitlines()[:2]))
        with self.assertRaises(ValueError):
            compare(self.d,self.n)

if __name__=='__main__':
    unittest.main()
