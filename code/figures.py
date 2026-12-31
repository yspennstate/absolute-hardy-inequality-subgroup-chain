"""Figure: symmetric frequency sets and L1 norms."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9, "pdf.fonttype": 42})
row = lambda j: [s * 2 ** j * m for m in range(1, 2 ** j, 2) for s in (1, -1)]
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6))
for j in range(1, 5):
    axs[0].plot(row(j), [j] * len(row(j)), "k|", ms=9)
    assert len(row(j)) == 2 ** j
axs[0].set_yticks([1, 2, 3, 4]); axs[0].set_ylim(0.4, 4.6)
axs[0].set_xlabel("$p$"); axs[0].set_ylabel("$v(p)$")
Js, norms = range(1, 9), []
for J in Js:
    M = 1 << (2 * J + 3)
    a = np.zeros(M)
    for j in range(1, J + 1):
        a[np.array(row(j)) % M] = 1
    norms.append(np.abs(np.fft.ifft(a) * M).mean())
print("norms", np.round(norms, 3))
axs[1].plot(Js, norms, "ko", ms=4)
axs[1].plot(Js, [7 * J / 96 for J in Js], "k--", lw=1)
axs[1].plot(Js, [2 * J - 3 + (J + 3) / 2 ** J for J in Js], "ks", mfc="none", ms=4)
axs[1].set_xlabel("$J$"); axs[1].set_ylim(0)
fig.tight_layout()
fig.savefig("fig_hardy.pdf", bbox_inches="tight", metadata={"CreationDate": None})
