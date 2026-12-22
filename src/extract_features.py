"""Frozen features with the published FMCIB scaling, plus Navarra (T3) for both models.
Common representation: 1 mm 64^3 patches, HU clipped to [-1000, 400]. LIDC/LUNA25/NLST patches are stored as
(HU + 1000) / 1400; Navarra crops (raw HU) are clipped the same way.
FMCIB: central 50^3, (max(HU,-1024)+1024)/3072, axes (z,y,x)->(x,y,z) as before.
CT-FM: whole patch, [-1024, 2048] HU -> [0, 1], last stage average-pooled.
Writes features_v2/{fmcib,ctfm}_{lidc,luna25,nlst,navarra}.npy and features_v2/index_navarra.csv. No labels are read."""
import os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as T  # noqa: E402
from monai.networks.nets import resnet50 as resnet50_monai  # noqa: E402
from lighter_zoo import SegResEncoder  # noqa: E402
OUT = f"{T.ROOT}/features_v2"


def fmcib_model():
    m = resnet50_monai(pretrained=False, n_input_channels=1, widen_factor=2, conv1_t_stride=2, feed_forward=False)
    ck = torch.load(f"{T.DATA}/weights/fmcib.torch", map_location="cpu")
    sd = ck["trunk_state_dict"] if "trunk_state_dict" in ck else {k.replace("model.backbone.", ""): v for k, v in ck["state_dict"].items()}
    miss = m.load_state_dict(sd, strict=False); print("missing", len(miss.missing_keys), "unexpected", len(miss.unexpected_keys), flush=True)
    return m.cuda().eval().half()


@torch.no_grad()
def ctfm(m, X, bs=16):
    F = []
    for i in range(0, len(X), bs):
        x = torch.from_numpy(np.asarray(X[i:i + bs]).astype(np.float32)).cuda()
        b = (((x * 1400 - 1000) + 1024) / 3072).clamp(0, 1)[:, None]
        with torch.autocast("cuda", dtype=torch.float16):
            o = m(b)[-1]
        F.append(torch.nn.functional.adaptive_avg_pool3d(o.float(), 1).flatten(1).cpu().numpy())
    return np.concatenate(F)


@torch.no_grad()
def fmcib(m, X, bs=16):
    F = []
    for i in range(0, len(X), bs):
        x = torch.from_numpy(np.asarray(X[i:i + bs]).astype(np.float32)).cuda()
        hu = x[:, 7:57, 7:57, 7:57] * 1400 - 1000
        b = ((hu.clamp(min=-1024) + 1024) / 3072).permute(0, 3, 2, 1)[:, None].half()
        F.append(m(b).float().cpu().numpy())
    return np.concatenate(F)


def navarra():
    idx = pd.read_csv(f"{T.DATA}/navarra/index_navarra.csv")
    X = []
    for u, a in zip(idx.uid, idx.AnnotationID):
        z = np.load(f"{T.DATA}/navarra/crops/{u}.npz"); k = [str(v) for v in z["ann"]].index(str(a))
        X.append((np.clip(z["crops"][k].astype(np.float32), -1000, 400) + 1000) / 1400)
    idx[["uid", "AnnotationID"]].to_csv(f"{OUT}/index_navarra.csv", index_label="row")
    return np.stack(X).astype(np.float16)


def main():
    os.makedirs(OUT, exist_ok=True)
    X, _ = T.load_lidc()
    sets = dict(lidc=X, luna25=np.load(f"{T.DATA}/luna25/luna25_X.npy", mmap_mode="r"),
                nlst=np.load(f"{T.DATA}/nlst/nlst_X.npy", mmap_mode="r"), navarra=navarra())
    m = fmcib_model()
    for k, A in sets.items():
        f = f"{OUT}/fmcib_{k}.npy"
        if not os.path.exists(f):
            F = fmcib(m, A); np.save(f, F); print("fmcib", k, F.shape, bool(np.isfinite(F).all()), flush=True)
    del m; torch.cuda.empty_cache()
    c = SegResEncoder.from_pretrained("project-lighter/ct_fm_feature_extractor").cuda().eval()
    for k, A in sets.items():
        f = f"{OUT}/ctfm_{k}.npy"
        if not os.path.exists(f):
            F = ctfm(c, A); np.save(f, F); print("ctfm", k, F.shape, flush=True)
    print("FEATS_V2_DONE", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4); main()
