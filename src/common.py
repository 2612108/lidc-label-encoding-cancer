"""Shared data loading, label encodings, losses, scores and statistics.

Paths: ROOT is the working folder (features, predictions, results); DATA holds the prepared inputs listed in the README."""
import os, json, csv, pickle
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

ROOT = os.environ.get("LABELENC_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("LABELENC_DATA", f"{ROOT}/data")
NOUT = dict(E1=1, E2=1, E3=3, E4=1, E5=5, E6=4, E7=1)
NB = 2000
EPS = 1e-6


def load_lidc():
    ratings = json.load(open(f"{DATA}/lidc/reader_ratings.json"))
    dbs = [pickle.load(open(f"{DATA}/lidc/nodules_db_{s}.pkl", "rb")) for s in ("train", "val")]
    db = dbs[0] + dbs[1]
    X = np.zeros((len(db), 64, 64, 64), np.float16)
    for i, n in enumerate(db):
        X[i] = np.load(f"{DATA}/lidc/patches/{n['annotation_id']}.npz")["patch"]
    hist = np.zeros((len(db), 5), np.float32)
    for i, n in enumerate(db):
        r = np.clip(np.array(ratings[str(n["annotation_id"])], int), 1, 5)
        hist[i] = np.bincount(r - 1, minlength=5) / len(r)
    meta = dict(
        mal=np.array([n["malignancy"] for n in db], np.float32),
        pid=np.array([n["patient_id"] for n in db]),
        ann=np.array([n["annotation_id"] for n in db]),
        nread=np.array([len(n["annotation_ids"]) for n in db]),
        diam=np.array([n["diameter"] for n in db], np.float32),
        hist=hist,
    )
    return X, meta


def targets(meta, enc):
    """Return (target array, keep mask) for one encoding."""
    m = meta["mal"]
    indet = (m >= 2.5) & (m <= 3.5)
    if enc in ("E1", "E7"):
        return (m > 3.5).astype(np.float32), ~indet
    if enc == "E2":
        return (m > 3.5).astype(np.float32), np.ones(len(m), bool)
    if enc == "E3":
        return np.where(m < 2.5, 0, np.where(m <= 3.5, 1, 2)).astype(np.int64), np.ones(len(m), bool)
    if enc == "E4":
        return ((m - 1) / 4).astype(np.float32), np.ones(len(m), bool)
    if enc == "E5":
        return meta["hist"], np.ones(len(m), bool)
    if enc == "E6":
        return (np.floor(m + 0.5).clip(1, 5) - 1).astype(np.int64), np.ones(len(m), bool)  # ordinal level 0..4
    raise ValueError(enc)


def loss_fn(enc, out, t):
    if enc in ("E1", "E2"):
        return F.binary_cross_entropy_with_logits(out[:, 0], t)
    if enc == "E7":
        return F.binary_cross_entropy_with_logits(out[:, 0], t * 0.9 + 0.05)  # label smoothing eps = 0.1
    if enc == "E4":
        return F.binary_cross_entropy_with_logits(out[:, 0], t)
    if enc == "E3":
        return F.cross_entropy(out, t)
    if enc == "E5":
        return F.kl_div(F.log_softmax(out, 1), t, reduction="batchmean")
    if enc == "E6":  # CORN: task k uses samples with level >= k, target 1[level > k]
        tot, n = 0.0, 0
        for k in range(4):
            s = t >= k
            if s.any():
                tot = tot + F.binary_cross_entropy_with_logits(out[s, k], (t[s] > k).float(), reduction="sum"); n += int(s.sum())
        return tot / max(n, 1)
    raise ValueError(enc)


def score(enc, out):
    """Malignancy score in [0, 1] used for every test (PROTOCOL.md §6)."""
    if enc in ("E1", "E2", "E4", "E7"):
        return torch.sigmoid(out[:, 0])
    if enc == "E3":
        return torch.softmax(out, 1)[:, 2]
    if enc == "E5":
        p = torch.softmax(out, 1); return (p * torch.arange(5, device=out.device)).sum(1) / 4
    if enc == "E6":
        cp = torch.cumprod(torch.sigmoid(out), 1)  # P(level > k)
        return cp.sum(1) / 4
    raise ValueError(enc)


def cluster_boot(pid, fn, nb=NB, seed=0):
    """Patient-cluster bootstrap of a statistic fn(idx) -> float or array."""
    rng = np.random.RandomState(seed)
    up, inv = np.unique(pid, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(up))]
    out = []
    for _ in range(nb):
        pick = rng.randint(0, len(up), len(up))
        idx = np.concatenate([members[k] for k in pick])
        try:
            out.append(fn(idx))
        except ValueError:
            continue
    return np.array(out)


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def calib(y, p):
    p = np.clip(p, EPS, 1 - EPS); lg = np.log(p / (1 - p))
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(lg[:, None], y)
    slope = float(lr.coef_[0, 0])
    # calibration-in-the-large: intercept with slope fixed at 1 (offset model, Newton steps)
    a = 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(lg + a))); g = (y - q).sum(); h = (q * (1 - q)).sum(); a += g / h
    bins = np.minimum((p * 10).astype(int), 9)
    ece = float(sum(abs(y[bins == b].mean() - p[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any()))
    return dict(slope=slope, citl=float(a), ece=ece, brier=float(((p - y) ** 2).mean()), mean_pred=float(p.mean()), prevalence=float(y.mean()))


def t1_data():
    m = np.load(f"{DATA}/luna25/luna25_meta.npz", allow_pickle=True)
    t = list(csv.DictReader(open(f"{DATA}/luna25/luna25_linked.csv")))
    dia = np.array([float(x["nlst_long_dia"]) if x["matched"] == "True" and x["nlst_long_dia"] not in ("", "nan") else np.nan for x in t])
    av = np.load(f"{DATA}/luna25/auto_vol.npy"); autod = np.cbrt(6 * av / np.pi)
    return dict(y=m["label"].astype(int), pid=np.array([str(x["PatientID"]) for x in t]), dia=dia, autod=autod)


def t2_data():
    r = list(csv.DictReader(open(f"{DATA}/nlst/nlst_meta.csv")))
    y = np.array([int(x["label"]) for x in r]); inl = np.array([x["in_luna25"] == "True" for x in r])
    src = np.array([x["source"] for x in r]); pid = np.array([x["PatientID"] for x in r]); dia = np.array([float(x["diam_mm"]) for x in r])
    keep = (~inl) & (y >= 0)
    return dict(keep=keep, y=y, pid=pid, dia=dia, src=src)
