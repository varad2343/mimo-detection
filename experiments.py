"""4x4 detection study: bit error rate and search cost. Writes results/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mimo import ber, constellation, draw, k_best, mmse, sic, sphere, zf, zf_theory_qpsk

snrs = [0, 4, 8, 12, 16]
out = Path("results")
out.mkdir(exist_ok=True)
results = {}
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, scheme in zip(axes, ("qpsk", "16qam")):
    points = constellation(scheme)[0]
    detectors = {"ZF": zf, "MMSE": mmse, "MMSE-SIC": sic, "K-best (K=4)": lambda *a: k_best(*a, k=4),
                 "K-best (K=16)": lambda *a: k_best(*a, k=16), "Sphere (ML)": None}
    table = {n: [] for n in detectors}
    nodes = []
    for db in snrs:
        h, y, idx, n0 = draw(np.random.default_rng(100 + db), 20_000, 4, 4, scheme, db)
        for name, d in detectors.items():
            got = sphere(h, y, points, n0, count=nodes) if d is None else d(h, y, points, n0)
            table[name].append(ber(got, idx, scheme))
        print(scheme, db, {n: f"{v[-1]:.2e}" for n, v in table.items()}, "nodes", round(nodes[-1], 1), flush=True)
    results[scheme] = {"ber": table, "nodes": nodes, "exhaustive": len(points) ** 4}
    for name, values in table.items():
        shown = [(s, v) for s, v in zip(snrs, values) if v > 0]
        ax.semilogy(*zip(*shown), "o-", ms=3, label=name)
    if scheme == "qpsk":
        ax.semilogy(snrs, [zf_theory_qpsk(s, 4, 4) for s in snrs], "k--", lw=0.8, label="ZF theory")
    ax.set(title=f"4x4 {scheme.upper()}", xlabel="Eb/N0 per antenna (dB)", ylabel="BER")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(out / "ber.png", dpi=160)
results["snr_db"] = snrs
(out / "results.json").write_text(json.dumps(results, indent=1))
