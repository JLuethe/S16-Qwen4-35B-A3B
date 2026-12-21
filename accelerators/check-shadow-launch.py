"""Stop before descriptor allocation. Never start a worker."""
import os
import runpy
import sys
import tempfile
from unittest.mock import patch


class Accepted(Exception):
    pass


with tempfile.TemporaryDirectory() as directory:
    for mask, depth, extra, accepted in [
        ('0',4,{},True), ('15',4,{},True), ('16',4,{},False),
        ('01',4,{},False), ('0',3,{},False), ('0',4,{'X2_ADAPT':'1'},False),
        ('0',4,{'X2_OBSERVER_CONTROL':'1'},False), ('0',4,{'X2_LOGIT_DIR':''},False)
    ]:
        env = dict(H=directory, X2_SHADOW_MASK=mask, X2_PAIRED='1', X2_LOGIT_DIR=directory)
        with patch.dict(os.environ, {**env, **extra}, clear=True), \
             patch('os.memfd_create', side_effect=Accepted), \
             patch('subprocess.Popen', side_effect=AssertionError), \
             patch.object(sys,'argv',['multi.py',str(depth),'4','8']):
            try:
                runpy.run_path('multi.py')
            except Accepted:
                assert accepted
            except ValueError:
                assert not accepted
            else:
                raise AssertionError
