# -*- coding: utf-8 -*-
"""Score the TAU sweep and pick the operating TAU by a documented rule.

RULE: choose the LOOSEST tau (largest value = least perturbation demanded) whose
protection rate is within one image of the best observed rate. Rationale: tau is
the knob that trades perturbation size against protection; once protection has
plateaued, spending more noise buys nothing, and the CW L2 term is what we are
trying to keep small. Ties break toward lower mean LPIPS.

Writes results/tau_choice.json so downstream sweeps can read the decision.
"""
import os, csv, json, glob
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
THRESH = 0.30                      # antelopev2 same-person threshold

def load(name):
    try:
        return list(csv.DictReader(open(os.path.join(RES, name))))
    except FileNotFoundError:
        return []

ism = load("tausweep_ism.csv")
lpips = {r["tag"]: r for r in load("tausweep_lpips.csv")}
att = {}
for p in glob.glob(os.path.join(HERE, "protected_tausweep", "*.json")):
    rec = json.load(open(p))
    if rec.get("success"):
        att[os.path.basename(p)[:-5]] = rec

by_tau = defaultdict(list)
for r in ism:
    tag = r["tag"]
    v = r.get("ISM_src")
    if not v:
        continue
    by_tau[float(r["tau"])].append(dict(
        src=r["src"], ism=float(v),
        lpips=float(lpips[tag]["LPIPS"]) if tag in lpips else None,
        L2=att[tag]["L2"] if tag in att else None,
        s=att[tag]["s"] if tag in att else None))

if not by_tau:
    raise SystemExit("no ISM rows yet -- run eval_tau_sweep.py --ism first")

rows = []
for tau in sorted(by_tau, reverse=True):
    e = by_tau[tau]
    n = len(e)
    prot = sum(1 for x in e if x["ism"] < THRESH)
    lp = [x["lpips"] for x in e if x["lpips"] is not None]
    l2 = [x["L2"] for x in e if x["L2"] is not None]
    rows.append(dict(tau=tau, n=n, protected=prot, rate=prot / n,
                     mean_ism=sum(x["ism"] for x in e) / n,
                     mean_lpips=(sum(lp) / len(lp)) if lp else float("nan"),
                     mean_L2=(sum(l2) / len(l2)) if l2 else float("nan")))

print(f"{'tau':>7}{'n':>4}{'prot':>6}{'rate':>8}{'meanISM':>10}{'meanLPIPS':>11}{'meanL2':>9}")
for r in rows:
    print(f"{r['tau']:>7.2f}{r['n']:>4}{r['protected']:>6}{r['rate']:>8.2f}"
          f"{r['mean_ism']:>10.4f}{r['mean_lpips']:>11.4f}{r['mean_L2']:>9.1f}")

best = max(r["protected"] for r in rows)
cands = [r for r in rows if r["protected"] >= best - 1]        # within one image of best
choice = sorted(cands, key=lambda r: (-r["tau"], r["mean_lpips"]))[0]

print(f"\nbest protected count = {best}/{max(r['n'] for r in rows)}")
print(f"candidates within 1 image: {[r['tau'] for r in cands]}")
print(f"=> CHOSEN TAU = {choice['tau']:+.2f}  "
      f"(rate {choice['rate']:.2f}, meanISM {choice['mean_ism']:.4f}, "
      f"meanLPIPS {choice['mean_lpips']:.4f}, meanL2 {choice['mean_L2']:.1f})")

os.makedirs(RES, exist_ok=True)
json.dump(dict(chosen_tau=choice["tau"], rule="loosest tau within 1 image of best "
               "protection count; tie-break lower mean LPIPS",
               threshold=THRESH, table=rows),
          open(os.path.join(RES, "tau_choice.json"), "w"), indent=1)
print(f"\nsaved -> {RES}/tau_choice.json")
