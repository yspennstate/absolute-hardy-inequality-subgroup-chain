"""Exact counts and sums, and a numerical look at Corollary 1.3. Exit status 1 on failure."""
import sys
from fractions import Fraction as Fr
import numpy as np

fails = 0
out = open("check_output.txt", "w", encoding="utf-8", buffering=1)


def report(name, ok, detail=""):
    global fails
    fails += not ok
    line = f"{'PASS' if ok else 'FAIL'}  {name}  {detail}"
    print(line)
    out.write(line + "\n")


val = lambda p: (p & -p).bit_length() - 1
rows = {}
for p in range(1, 4 ** 7):
    if p < 4 ** val(p):
        rows.setdefault(val(p), []).extend((p, -p))
report("row j has 2^j elements, 1 <= j <= 6", all(len(rows[j]) == 2 ** j for j in range(1, 7)) and 0 not in rows)

ok = True
for L in range(1, 13):
    N = 2 ** L
    S = sum(Fr(2, 2 ** j) * sum(1 - Fr(k, N) for k in range(2 ** j, 2 ** (j + 1))) for j in range(L))
    ok &= S == 2 * L - 3 + Fr(L + 3, N)
report("weighted sum for the Fejer example, 1 <= L <= 12", ok)


def norm1(freq, coef, M=1 << 15):
    a = np.zeros(M, complex)
    a[np.array(freq) % M] = coef
    return np.abs(np.fft.ifft(a) * M).mean()


rng = np.random.default_rng(5)
best = 0.0
for J in range(1, 7):
    fr = [p for j in range(1, J + 1) for p in rows[j]]
    wt = np.array([2.0 ** -val(abs(p)) for p in fr])
    for _ in range(60):
        kind = rng.integers(3)
        c = np.ones(len(fr)) if kind == 0 else rng.normal(size=len(fr)) if kind == 1 else np.exp(2j * np.pi * rng.random(len(fr)))
        c = c * 2.0 ** (-rng.random() * np.array([val(abs(p)) for p in fr]))
        best = max(best, float(np.sum(wt * np.abs(c)) / norm1(fr, c)))
report("ratio of the two sides over 360 coefficient choices below 96/7", best < 96 / 7, f"largest {best:.4f}")
sys.exit(1 if fails else 0)
