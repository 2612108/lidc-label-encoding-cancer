"""Protocol v2: converged L2 linear heads (float64 L-BFGS) for E1-E7 over 20 LIDC patient splits.
lambda in 10^-5..10^0 chosen by unpenalized validation loss. Env FM=fmcib|ctfm; GRIDX=x extends the penalty grid to 10^2 (Amendment V2-1).
Writes preds_v2/{FM}_split{s}.npz (raw outputs per encoding for luna25/nlst/navarra) and results_v2/runs_{FM}.jsonl."""
import os, sys, json, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as T  # noqa: E402
ROOT = T.ROOT; FM = os.environ.get("FM", "fmcib"); X = os.environ.get("GRIDX", ""); LMAX = 3 if X else 1; DEV = "cuda"; torch.set_default_dtype(torch.float64)
TESTS = ("luna25", "nlst", "navarra")


def fit(enc, Ftr, ttr, lam, seed):
    torch.manual_seed(seed)
    h = torch.nn.Linear(Ftr.shape[1], T.NOUT[enc]).to(DEV).double()
    opt = torch.optim.LBFGS(h.parameters(), lr=1, max_iter=5000, tolerance_grad=1e-6, tolerance_change=0, history_size=50, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); l = T.loss_fn(enc, h(Ftr), ttr) + 0.5 * lam * (h.weight ** 2).sum(); l.backward(); return l
    for _ in range(50):  # restart L-BFGS until the gradient criterion or 5000 iterations in total
        opt.step(closure)
        if max(float(p.grad.abs().max()) for p in h.parameters()) < 1e-6 or opt.state[opt._params[0]]["n_iter"] >= 5000: break
    closure(); g = max(float(p.grad.abs().max()) for p in h.parameters())
    return h, g, int(opt.state[opt._params[0]]["n_iter"])


def split(pid, seed):
    up = np.array(sorted(set(pid))); rng = np.random.RandomState(seed); rng.shuffle(up)
    va = set(up[:round(0.15 * len(up))])
    return np.array([i for i, p in enumerate(pid) if p not in va]), np.array([i for i, p in enumerate(pid) if p in va])


def main():
    L = np.load(f"{ROOT}/results/lidc_meta.npz", allow_pickle=True); meta = {k: L[k] for k in ("mal", "pid", "hist")}
    Fe = {k: np.load(f"{ROOT}/features_v2/{FM}_{k}.npy").astype(np.float64) for k in ("lidc",) + TESTS}
    log = open(f"{ROOT}/results_v2{X}/runs_{FM}.jsonl", "a")
    for s in range(20):
        f = f"{ROOT}/preds_v2{X}/{FM}_split{s}.npz"
        if os.path.exists(f): continue
        itr, iva = split(meta["pid"], s); t0 = time.time()
        mu, sd = Fe["lidc"][itr].mean(0), Fe["lidc"][itr].std(0) + 1e-6
        G = {k: torch.tensor((v - mu) / sd, device=DEV) for k, v in Fe.items()}
        out = {}
        for enc in ("E1", "E2", "E3", "E4", "E5", "E6", "E7"):
            t, keep = T.targets(meta, enc); a, b = itr[keep[itr]], iva[keep[iva]]
            tt = torch.tensor(t, device=DEV)
            if tt.is_floating_point(): tt = tt.double()
            best = None
            for lam in 10.0 ** np.arange(-5, LMAX):
                h, g, it = fit(enc, G["lidc"][a], tt[a], lam, s)
                with torch.no_grad(): vl = float(T.loss_fn(enc, h(G["lidc"][b]), tt[b]))
                if best is None or vl < best[1]: best = (h, vl, lam, g, it)
            h, vl, lam, g, it = best
            with torch.no_grad():
                for k in TESTS: out[f"{enc}_{k}"] = h(G[k]).cpu().numpy()
            rec = dict(fm=FM, split=s, enc=enc, lam=float(lam), val_loss=vl, grad_max=g, n_iter=it, n_train=int(len(a)), n_val=int(len(b)))
            log.write(json.dumps(rec) + "\n"); log.flush()
        np.savez(f, **out); print(FM, "split", s, f"{time.time() - t0:.0f}s", flush=True)
    print("TRAIN_V2_DONE", FM, flush=True)


if __name__ == "__main__":
    main()
