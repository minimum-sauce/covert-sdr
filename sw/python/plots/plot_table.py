"""Summary table (terminal, CSV and LaTeX) from the files written by sweep_codebook_splitter.py.

For every Alice TX gain, with the jammer off and on, averaged over the repeats:
  Bob error          = share of Alice's transmitted slots that Bob decoded to the wrong message
  Willie detection   = share of Alice's transmitted slots whose energy is above Willie's threshold
                       (threshold set so that about 5% of the silent slots give a false alarm)
"""
import csv
import glob
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]            # covert-sdr/ (adjust if needed)
IN_DIR = ROOT / "willie_captures" / "parameter_sweep_codebook_splitter"
OUT_DIR = ROOT / "graphs" / "parameter_sweep_codebook_splitter_wireless"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SHOW_STD = False                                      # True: show mean +- standard deviation over the repeats

NEEDED = ("tx_gain", "jammer_on", "bob_acc", "pd_cal", "alice_vs_jammer_db")

# (gain, jammer on) -> lists of per-capture values
data = defaultdict(lambda: dict(err=[], pd=[], ratio=[]))
for path in sorted(glob.glob(str(IN_DIR / "*.npz"))):
    with np.load(path) as d:
        if any(k not in d.files for k in NEEDED):
            print(f"Skipping {Path(path).name} (not from sweep_codebook_splitter.py)")
            continue
        key = (float(d["tx_gain"]), bool(d["jammer_on"]))
        data[key]["err"].append(100 * (1 - float(d["bob_acc"])))
        data[key]["pd"].append(100 * float(d["pd_cal"]))
        data[key]["ratio"].append(float(d["alice_vs_jammer_db"]))

if not data:
    raise SystemExit(f"No usable captures in {IN_DIR}")

gains = sorted({g for g, _ in data}, reverse=True)    # strongest Alice first


def cell(vals, latex=False):
    if not vals:
        return "--"
    m = np.mean(vals)
    if SHOW_STD and len(vals) > 1:
        s = np.std(vals, ddof=1)
        return f"{m:.1f} $\\pm$ {s:.1f}" if latex else f"{m:.1f} ± {s:.1f}"
    return f"{m:.1f}"


def ratio_of(g):
    vals = data[(g, False)]["ratio"] + data[(g, True)]["ratio"]
    return float(np.mean(vals))


n_max = max(len(v["err"]) for v in data.values())

# ---------------- terminal ----------------
print(f"\n{'':>8} {'':>10} | {'Jammer off':^28} | {'Jammer on':^28}")
print(f"{'TX gain':>8} {'vs jammer':>10} | {'Bob err %':>13} {'Willie det %':>14} | {'Bob err %':>13} {'Willie det %':>14}")
for g in gains:
    off, on = data[(g, False)], data[(g, True)]
    print(f"{g:>8.0f} {ratio_of(g):>+10.0f} | {cell(off['err']):>13} {cell(off['pd']):>14} | "
          f"{cell(on['err']):>13} {cell(on['pd']):>14}")
print("(TX gain in dB; 'vs jammer' = Alice relative to the jammer's maximum at the receiver, in dB)\n")

# ---------------- CSV ----------------
csv_path = OUT_DIR / "table_summary.csv"
with open(csv_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["tx_gain_db", "alice_vs_jammer_db", "jammer", "n_captures",
                "bob_error_pct_mean", "bob_error_pct_std", "willie_detection_pct_mean",
                "willie_detection_pct_std"])
    for g in gains:
        for jam in (False, True):
            v = data[(g, jam)]
            if not v["err"]:
                continue
            sd = lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
            w.writerow([f"{g:.0f}", f"{ratio_of(g):.1f}", "on" if jam else "off", len(v["err"]),
                        f"{np.mean(v['err']):.2f}", f"{sd(v['err']):.2f}",
                        f"{np.mean(v['pd']):.2f}", f"{sd(v['pd']):.2f}"])

# ---------------- LaTeX (needs \usepackage{booktabs}) ----------------
lines = [
    r"\begin{table}[t]",
    r"\centering",
    rf"\caption{{Bob's decoding error and Willie's detection probability (at about 5\% false alarm) "
    rf"versus Alice's TX gain, averaged over up to {n_max} captures per setting. "
    rf"The second column is Alice's power relative to the jammer's maximum at the receiver.}}",
    r"\label{tab:sweep}",
    r"\begin{tabular}{rrrrrr}",
    r"\toprule",
    r" & & \multicolumn{2}{c}{Jammer off} & \multicolumn{2}{c}{Jammer on} \\",
    r"\cmidrule(lr){3-4} \cmidrule(lr){5-6}",
    r"TX gain (dB) & vs jammer (dB) & Bob error (\%) & Willie det. (\%) & Bob error (\%) & Willie det. (\%) \\",
    r"\midrule",
]
for g in gains:
    off, on = data[(g, False)], data[(g, True)]
    lines.append(f"${g:.0f}$ & ${ratio_of(g):+.0f}$ & {cell(off['err'], True)} & {cell(off['pd'], True)} "
                 f"& {cell(on['err'], True)} & {cell(on['pd'], True)} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

tex_path = OUT_DIR / "table_summary.tex"
tex_path.write_text("\n".join(lines) + "\n")
print(f"Saved {csv_path.name} and {tex_path.name} in {OUT_DIR}")