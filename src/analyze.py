"""Main analysis. Score = mean over the 20 split heads. Writes results_v2/main.json."""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.metrics import roc_auc_score as AUC
import common as A
def sig(x): return 1 / (1 + np.exp(-x))
def sm(x): e = np.exp(x - x.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
RO = {"E1": lambda o: sig(o[:, 0]), "E2": lambda o: sig(o[:, 0]), "E4": lambda o: sig(o[:, 0]), "E7": lambda o: sig(o[:, 0]),
      "E3": lambda o: sm(o)[:, 2], "E3_pIM": lambda o: sm(o)[:, 1:].sum(1),
      "E5": lambda o: (sm(o) * np.arange(5)).sum(1) / 4, "E5_p45": lambda o: sm(o)[:, 3:].sum(1),
      "E6": lambda o: np.cumprod(sig(o), 1).sum(1) / 4, "E6_p45": lambda o: np.cumprod(sig(o), 1)[:, 2]}
ROOT = A.ROOT; X = os.environ.get("GRIDX", ""); R = f"{ROOT}/results_v2{X}"; M = 0.03
d = A.t1_data(); n = A.t2_data(); k2 = n["keep"]; l2 = k2 & (n["src"] == "lidc_annot_nlst501")
nv = pd.read_csv(f"{ROOT}/features_v2/index_navarra.csv").merge(
    pd.read_csv(f"{A.DATA}/navarra/navarra_nodules.csv")[["uid", "label", "mask_diam_mm"]], on="uid")
SETS = {"T1": ("luna25", None, d["y"], d["pid"]), "T2all": ("nlst", k2, n["y"][k2], n["pid"][k2]),
        "T2lidc": ("nlst", l2, n["y"][l2], n["pid"][l2]), "T3": ("navarra", None, nv.label.values, nv.uid.values)}
ENC = ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]; SEC = ["E3_pIM", "E5_p45", "E6_p45"]


def verdict(c):
    if -M < c[0] and c[1] < M: return "within margin, CI excludes 0" if (c[0] > 0 or c[1] < 0) else "within margin"
    if c[1] < -M or c[0] > M: return "outside margin"
    return "inconclusive"


def get(sc, st):
    key, m, y, p = SETS[st]; s = sc[key]
    return s if m is None else s[m]


def diff(st, a, b):
    y, p = SETS[st][2], SETS[st][3]; a, b = get(a, st), get(b, st)
    g = A.cluster_boot(p, lambda i: AUC(y[i], a[i]) - AUC(y[i], b[i])); c = A.ci(g)
    return dict(diff=float(AUC(y, a) - AUC(y, b)), ci=c, verdict=verdict(c))


out = {}
for fm in ("fmcib", "ctfm"):
    Z = [np.load(f"{ROOT}/preds_v2{X}/{fm}_split{s}.npz") for s in range(20)]
    runs = [__import__("json").loads(l) for l in open(f"{R}/runs_{fm}.jsonl")]
    per = {nm: [{k: f(z[f"{nm.split('_')[0]}_{k}"]) for k in ("luna25", "nlst", "navarra")} for z in Z] for nm, f in RO.items() if nm in ENC + SEC}
    S = {nm: {k: np.mean([q[k] for q in L], 0) for k in ("luna25", "nlst", "navarra")} for nm, L in per.items()}
    o = {"auc": {nm: {st: dict(auc=float(AUC(SETS[st][2], get(S[nm], st))),
                              ci=A.ci(A.cluster_boot(SETS[st][3], lambda i, nm=nm, st=st: AUC(SETS[st][2][i], get(S[nm], st)[i]))))
                      for st in SETS} for nm in S},
         "primary": {e: diff("T1", S[e], S["E1"]) for e in ENC[1:]},
         "secondary_sets": {e: {st: diff(st, S[e], S["E1"]) for st in ("T2all", "T2lidc", "T3")} for e in ENC[1:]},
         "readout": {f"{a}_vs_{a.split('_')[0]}": {st: diff(st, S[a], S[a.split('_')[0]]) for st in SETS} for a in SEC},
         "readout_vs_E1": {a: {st: diff(st, S[a], S["E1"]) for st in SETS} for a in SEC},
         "split_variation": {}, "conv": {}}
    for e in ENC[1:] + SEC:
        v = [AUC(d["y"], per[e][s]["luna25"]) - AUC(d["y"], per["E1"][s]["luna25"]) for s in range(20)]
        o["split_variation"][e] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), min=float(min(v)), max=float(max(v)))
    for e in ENC:
        g = [r["grad_max"] for r in runs if r["enc"] == e]; lam = [r["lam"] for r in runs if r["enc"] == e]
        o["conv"][e] = dict(n=len(g), grad_max_max=float(max(g)), n_above_1e5=int(sum(x > 1e-5 for x in g)),
                            lam_values=sorted({float(x) for x in lam}), iters_max=int(max(r["n_iter"] for r in runs if r["enc"] == e)))
    # diameter baseline: T1 linked (NLST reader diameter), T3 mask diameter
    lk = ~np.isnan(d["dia"]); base = {}
    for e in ("E1", "E2", "E3", "E6"):
        y, p, s, dm = d["y"][lk], d["pid"][lk], S[e]["luna25"][lk], d["dia"][lk]
        base.setdefault("T1linked", {})[e] = dict(score_auc=float(AUC(y, s)), diam_auc=float(AUC(y, dm)), n=int(lk.sum()),
            diff=float(AUC(y, s) - AUC(y, dm)), ci=A.ci(A.cluster_boot(p, lambda i: AUC(y[i], s[i]) - AUC(y[i], dm[i]))))
        y, p, s, dm = nv.label.values, nv.uid.values, S[e]["navarra"], nv.mask_diam_mm.values
        base.setdefault("T3", {})[e] = dict(score_auc=float(AUC(y, s)), diam_auc=float(AUC(y, dm)), n=len(y),
            diff=float(AUC(y, s) - AUC(y, dm)), ci=A.ci(A.cluster_boot(p, lambda i: AUC(y[i], s[i]) - AUC(y[i], dm[i]))))
    o["diameter_baseline"] = base
    o["calibration"] = {st: {e: A.calib(SETS[st][2], np.clip(get(S[e], st), 1e-6, 1 - 1e-6)) for e in ENC} for st in ("T1", "T3")}
    out[fm] = o
json.dump(out, open(f"{R}/main.json", "w"), indent=1)
for fm, o in out.items():
    print(fm, "E1 AUC", {st: round(v["auc"], 3) for st, v in o["auc"]["E1"].items()})
    for e, v in o["primary"].items():
        print("  T1", e, round(v["diff"], 3), [round(c, 3) for c in v["ci"]], v["verdict"], "| T3", round(o["secondary_sets"][e]["T3"]["diff"], 3),
              [round(c, 3) for c in o["secondary_sets"][e]["T3"]["ci"]], "| split sd", round(o["split_variation"][e]["sd"], 4))
    for k, v in o["readout_vs_E1"].items(): print("  RO", k, {st: (round(x["diff"], 3), [round(c, 3) for c in x["ci"]]) for st, x in v.items()})
    print("  conv", {e: (v["n_above_1e5"], round(v["grad_max_max"], 7)) for e, v in o["conv"].items()})
    print("  diam", {s: {e: (round(x["score_auc"], 3), round(x["diam_auc"], 3)) for e, x in b.items()} for s, b in o["diameter_baseline"].items()})
