"""Inject partial-team FFT allocation failure; verify errors return without deadlock.

Linux/FFTW development test. Compiles a temporary LD_PRELOAD shim; production
libraries are never modified. Run directly with Python (no pytest required).
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
CHILD=r'''
import os
from pathlib import Path
import tempfile
import numpy as np
import beam as blm
from beam.power import fft_planes
s=blm.Setup(12,100.,blm.rings_linear(4.,3),k_max=4.,nthreads=2)
d=np.random.default_rng(1).normal(size=s.N)
precision=os.environ['TEST_PRECISION'];case=os.environ['TEST_CASE']
with tempfile.TemporaryDirectory() as td:
    path=Path(td)/'field.blmcoef'
    if case=='pool':
        co,hdr=blm.load_coefficients(d,s,Lbox=100.,precision=precision,nthreads=2)
        blm.save_ring_coefficients(path,co,hdr)
    os.environ['BEAM_TEST_FAIL_WORKER_FFT']=precision
    try:
        if case=='extract':
            blm.load_coefficients(d,s,Lbox=100.,precision=precision,nthreads=2)
        elif case=='planes':
            fft_planes(d,0,3,nthreads=2)
        elif case=='geometry':
            blm.Setup(12,100.,blm.rings_linear(4.,3),k_max=4.,nthreads=2)
        else:
            blm.bispectrum_multipoles(path,s,precision=precision,nthreads=2,compression='none')
    except RuntimeError as exc:
        assert '-2' in str(exc),str(exc)
        print('PASS',case,precision,flush=True)
    else:
        raise AssertionError('injected allocation failure was silently accepted')
'''


def main():
    with tempfile.TemporaryDirectory() as td:
        shim=Path(td)/'oom_inject.so'
        subprocess.run(['cc','-shared','-fPIC','-O2','-std=c11','-fopenmp',
                        str(ROOT/'tests/oom_inject.c'),'-o',str(shim),'-ldl','-pthread'],check=True)
        for case,precision in [('extract','f32'),('extract','f64'),('pool','f32'),
                               ('pool','f64'),('planes','f64'),('geometry','f64')]:
            env=dict(os.environ,PYTHONPATH=str(ROOT),LD_PRELOAD=str(shim),
                     OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
                     TEST_CASE=case,TEST_PRECISION=precision)
            subprocess.run([sys.executable,'-c',CHILD],env=env,check=True,timeout=30)
    print('All 6 partial-team allocation failure tests passed')


if __name__=='__main__':
    main()
