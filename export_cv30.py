"""Writes cv30.bin, the input of brute.c: the matrices C_(W,{v}) of the 30-node test problems
(100 problems x 30 nodes x 6 x 6 doubles), read from res_d30_*.npz."""
import glob
import numpy as np
files = sorted(glob.glob("res_d30_*.npz"), key=lambda s: int(s.split('_')[2]))
Cv = np.concatenate([np.load(f)['Cv'] for f in files])
assert Cv.shape[1:] == (30, 6, 6), Cv.shape
np.ascontiguousarray(Cv, dtype=np.float64).tofile("cv30.bin")
print("cv30.bin:", Cv.shape[0], "problems")
