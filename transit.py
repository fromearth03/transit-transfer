"""Planet or false alarm? Train on Kepler, test on TESS.

A dip in starlight can be a planet, two stars eclipsing each other, or noise. Kepler has thousands of settled cases.
This project measures how much of what a network learns there still holds for TESS, a different telescope with
shorter observations and brighter stars, and how many TESS examples are needed to close the gap.

Data: NASA Exoplanet Archive (labels) and MAST public light curves on AWS.
"""
import argparse
import concurrent.futures as cf
import io
import json
import pathlib
import re
import time
import types
import urllib.parse
import urllib.request

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import median_filter
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from torch import nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = pathlib.Path("results")
TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?format=csv&query="
EXOFOP = "https://exofop.ipac.caltech.edu/tess/download_toi.php?output=csv"
S3 = "https://stpubdata.s3.amazonaws.com/"
GLOBAL, LOCAL = 201, 61
NUMBERS = ["log_period", "log_depth", "log_duration", "duty", "star_radius", "star_temp", "star_logg", "log_snr"]


def get(url, tries=4):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=90) as reply:
                return reply.read()
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))


def table(sql):
    return pd.read_csv(io.BytesIO(get(TAP + urllib.parse.quote_plus(sql))))


def kepler_labels():
    """The columns koi_score, koi_pdisposition and koi_fpflag_* are left out on purpose: they contain the answer."""
    frame = table("select kepid,koi_disposition,koi_period,koi_time0bk,koi_duration,koi_depth,koi_srad,koi_steff,koi_slogg,ra,dec "
                  "from cumulative where koi_disposition='CONFIRMED' or koi_disposition='FALSE POSITIVE'")
    frame.columns = ["star", "status", "period", "epoch", "duration", "depth", "star_radius", "star_temp", "star_logg", "ra", "dec"]
    frame["planet"] = (frame.status == "CONFIRMED").astype(int)
    return frame.dropna(subset=["period", "epoch", "duration", "depth"]).query("depth > 0").reset_index(drop=True)


def tess_labels():
    """CP and KP are planets, FP and FA are not. PC and APC are still open cases and are not used for scoring."""
    frame = table("select tid,tfopwg_disp,pl_orbper,pl_tranmid,pl_trandurh,pl_trandep,st_rad,st_teff,st_logg,ra,dec,toi from toi")
    frame.columns = ["star", "status", "period", "epoch", "duration", "depth", "star_radius", "star_temp", "star_logg", "ra", "dec", "toi"]
    # The archive leaves the list of observed sectors empty, so it comes from ExoFOP.
    seen = pd.read_csv(io.BytesIO(get(EXOFOP)), usecols=["TOI", "Sectors"], dtype=str)
    frame["sectors"] = frame.toi.astype(float).round(2).map(dict(zip(seen.TOI.astype(float).round(2), seen.Sectors)))
    frame["epoch"] -= 2457000
    frame["planet"] = frame.status.map({"CP": 1, "KP": 1, "FP": 0, "FA": 0, "PC": -1, "APC": -1})
    frame = frame.dropna(subset=["period", "epoch", "duration", "depth", "planet"])
    return frame.query("depth > 0 and period > 0").reset_index(drop=True)


def seen_by_both(tess, kepler, arcsec=20):
    """TESS targets that are also Kepler targets would leak answers from training into the test."""
    from scipy.spatial import cKDTree

    def point(f):
        ra, dec = np.radians(f.ra), np.radians(f.dec)
        return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], 1)
    distance, _ = cKDTree(point(kepler)).query(point(tess))
    return distance < np.radians(arcsec / 3600)


def listing(prefix):
    text = get(f"{S3}?list-type=2&prefix={prefix}").decode()
    return re.findall(r"<Key>([^<]+)</Key>", text)


def spread(items, most):
    return [items[i] for i in np.unique(np.linspace(0, len(items) - 1, min(most, len(items))).astype(int))] if items else []


def kepler_files(row, most=8):
    name = f"{int(row.star):09d}"
    return spread([k for k in listing(f"kepler/public/lightcurves/{name[:4]}/{name}/") if k.endswith("_llc.fits")], most)


def tess_files(row, most=4):
    name = f"{int(row.star):016d}"
    found = []
    for sector in spread(sorted({int(s) for s in re.findall(r"\d+", str(row.sectors))}), 8):
        found += [k for k in listing(f"tess/public/tid/s{sector:04d}/{name[:4]}/{name[4:8]}/{name[8:12]}/{name[12:]}/") if k.endswith("-s_lc.fits")]
        if len(found) == most:
            break
    return found


def read(key):
    """Clean brightness of one star, about 10 minutes per point or longer, scaled so that normal is 0."""
    from astropy.io import fits
    with fits.open(io.BytesIO(get(S3 + key))) as file:
        data = file[1].data
        quality = data["SAP_QUALITY"] if "SAP_QUALITY" in data.names else data["QUALITY"]
        when, flux = np.asarray(data["TIME"], float), np.asarray(data["PDCSAP_FLUX"], float)
    keep = np.isfinite(when) & np.isfinite(flux) & (quality == 0)
    when, flux = when[keep], flux[keep]
    if len(when) < 100:
        return None
    flux = flux / np.median(flux) - 1
    if np.median(np.diff(when)) < 0.005:  # 2-minute data
        bins = np.floor((when - when[0]) * 144).astype(int)
        count = np.bincount(bins)
        full = count > 0
        when, flux = np.bincount(bins, when)[full] / count[full], np.bincount(bins, flux)[full] / count[full]
    return when, flux


def phase_of(when, period, epoch):
    return (when - epoch + period / 2) % period - period / 2


def flatten(when, flux, period, epoch, days):
    """Remove slow changes of the star with a running median. The dip itself is bridged first so it is not removed."""
    dip = np.abs(phase_of(when, period, epoch)) < 0.75 * days
    if dip.mean() > 0.6:
        return flux
    bridged = np.where(dip, np.interp(when, when[~dip], flux[~dip]), flux)
    step = np.median(np.diff(when))
    size = int(max(1.0, 4 * days) / step) | 1
    trend = median_filter(bridged, size=min(size, len(flux) // 2 * 2 - 1), mode="nearest")
    return flux - trend


def fold(phase, flux, low, high, bins):
    """Median brightness in equal slices of phase. Empty slices are filled from their neighbours."""
    edge = (phase - low) / (high - low) * bins
    keep = (edge >= 0) & (edge < bins)
    order = np.argsort(edge[keep])
    slot, value = edge[keep][order].astype(int), flux[keep][order]
    out = np.full(bins, np.nan)
    start = np.searchsorted(slot, np.arange(bins + 1))
    for i in range(bins):
        if start[i + 1] > start[i]:
            out[i] = np.median(value[start[i]:start[i + 1]])
    good = np.isfinite(out)
    if good.sum() < bins * 0.3:
        return None
    return np.interp(np.arange(bins), np.flatnonzero(good), out[good])


def views(when, flux, period, epoch, days):
    """Five pictures of the dip: whole orbit, close-up, odd dips, even dips, and half an orbit later.

    Odd and even dips of different depth, or a second dip half an orbit later, point to two stars and not a planet."""
    phase = phase_of(when, period, epoch)
    turn = np.round((when - epoch) / period).astype(int) % 2
    reach = min(2.5 * days, period / 2)
    whole = fold(phase, flux, -period / 2, period / 2, GLOBAL)
    close = fold(phase, flux, -reach, reach, LOCAL)
    if whole is None or close is None:
        return None
    odd, even = (fold(phase[turn == t], flux[turn == t], -reach, reach, LOCAL) for t in (1, 0))
    later = fold(phase_of(when, period, epoch + period / 2), flux, -reach, reach, LOCAL)
    odd, even = (close if v is None else v for v in (odd, even))
    later = np.zeros(LOCAL) if later is None else later
    depth = max(-np.median(close[LOCAL // 2 - 3:LOCAL // 2 + 4]), 1e-6)
    noise = np.median(np.abs(flux - np.median(flux))) * 1.48 + 1e-9
    inside = int((np.abs(phase) < days / 2).sum())
    return (np.clip(whole / depth, -5, 5), np.clip(np.stack([close, odd, even, later]) / depth, -5, 5),
            np.log10(depth / noise * np.sqrt(max(inside, 1)) + 1e-3))


def prepare(job):
    row, files = job
    try:
        parts = [p for p in map(read, files(row)) if p is not None]
        if not parts:
            return None
        days = row.duration / 24
        flat = [(w, flatten(w, f, row.period, row.epoch, days)) for w, f in parts]
        return views(np.concatenate([w for w, _ in flat]), np.concatenate([f for _, f in flat]), row.period, row.epoch, days)
    except Exception as error:
        return f"{type(error).__name__}: {error}"


def build(name, frame, files):
    """Download and fold every light curve, or reuse the saved result."""
    path = OUT / f"views_{name}.npz"
    if not path.exists():
        started, done = time.time(), []
        with cf.ProcessPoolExecutor(32) as pool:
            for i, item in enumerate(pool.map(prepare, [(types.SimpleNamespace(**r), files) for r in frame.to_dict("records")], chunksize=4)):
                done.append(item)
                if i % 500 == 499:
                    print(name, i + 1, "of", len(frame), f"{time.time() - started:.0f} s", flush=True)
        errors = [d for d in done if isinstance(d, str)]
        print(name, "no light curve:", sum(d is None for d in done), "errors:", len(errors), errors[:3], flush=True)
        ok = np.array([isinstance(d, tuple) for d in done])
        done = [d for d in done if isinstance(d, tuple)]
        if not done:
            raise SystemExit(f"no light curves found for {name}")
        np.savez_compressed(path, row=np.flatnonzero(ok), whole=np.stack([d[0] for d in done]).astype(np.float32),
                            close=np.stack([d[1] for d in done]).astype(np.float32), snr=np.array([d[2] for d in done], np.float32))
    saved = np.load(path)
    frame = frame.iloc[saved["row"]].reset_index(drop=True)
    frame["log_snr"] = saved["snr"]
    for column in ("period", "depth", "duration"):
        frame["log_" + column] = np.log10(frame[column])
    frame["duty"] = frame.duration / 24 / frame.period
    return frame, saved["whole"], saved["close"]


def tower(channels, sizes, squeeze):
    layers = []
    for size in sizes:
        layers += [nn.Conv1d(channels, size, 5, padding=2), nn.BatchNorm1d(size), nn.ReLU(), nn.Conv1d(size, size, 5, padding=2), nn.ReLU(), nn.MaxPool1d(squeeze, 2, squeeze // 2)]
        channels = size
    return nn.Sequential(*layers)


class DipNet(nn.Module):
    """Two towers, one for the whole orbit and one for the close-ups, as in AstroNet (Shallue and Vanderburg, 2018)."""

    def __init__(self):
        super().__init__()
        self.whole, self.close = tower(1, (16, 32, 64, 64), 5), tower(4, (16, 32, 64), 3)
        self.head = nn.Sequential(nn.Dropout(0.4), nn.LazyLinear(128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128, 1))

    def forward(self, whole, close):
        parts = self.whole(whole[:, None]), self.close(close)
        return self.head(torch.cat([p.flatten(1) for p in parts], 1))[:, 0]


def fit(whole, close, label, epochs=30, seed=0, start=None, rate=1e-3):
    torch.manual_seed(seed)
    net = DipNet()
    net.eval()(torch.zeros(1, GLOBAL), torch.zeros(1, 4, LOCAL))
    if start is not None:
        net.load_state_dict(start)
    whole, close, label = (torch.as_tensor(np.asarray(v), dtype=torch.float32) for v in (whole, close, label))
    optim = torch.optim.AdamW(net.parameters(), rate, weight_decay=1e-2)
    size = min(64, len(label))
    steps = max(1, len(label) // size)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs * steps)
    balance = (label == 0).sum() / (label == 1).sum().clamp(min=1)
    net.train()
    for _ in range(epochs):
        for pick in torch.randperm(len(label))[:steps * size].view(steps, size):
            a, b = whole[pick], close[pick]
            if torch.rand(1) < 0.5:  # a dip looks the same when time runs backwards
                a, b = a.flip(-1), b.flip(-1)
            a, b = a + 0.1 * torch.randn_like(a) * torch.rand(size, 1), b + 0.1 * torch.randn_like(b) * torch.rand(size, 1, 1)
            loss = nn.functional.binary_cross_entropy_with_logits(net(a, b), label[pick], pos_weight=balance)
            optim.zero_grad()
            loss.backward()
            optim.step()
            plan.step()
    return net.eval()


@torch.no_grad()
def chance(nets, whole, close):
    whole, close = torch.as_tensor(whole), torch.as_tensor(close)
    return np.mean([torch.sigmoid(n(whole, close)).numpy() for n in nets], 0)


def quality(truth, guess):
    return {"auc": round(float(roc_auc_score(truth, guess)), 3), "average_precision": round(float(average_precision_score(truth, guess)), 3),
            "planet_share": round(float(np.mean(truth)), 3), "cases": len(truth)}


def trees(frame, label):
    # With few examples, large leaves would leave the trees unable to split at all.
    leaf = int(np.clip(len(label) // 20, 3, 30))
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.04, num_leaves=15, min_child_samples=leaf, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.7, verbose=-1, seed=0).fit(frame[NUMBERS], label)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="use only this many cases per telescope, for a quick check")
    parser.add_argument("--candidates", action="store_true", help="also rank TESS candidates that nobody has settled yet")
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    kepler, every = kepler_labels(), tess_labels()
    both = seen_by_both(every, kepler)
    settled = every[~both & (every.planet >= 0)]
    print("kepler", len(kepler), "tess", len(settled), "removed, seen by both", int((both & (every.planet >= 0)).sum()), flush=True)
    if args.limit:
        kepler, settled = kepler.sample(args.limit, random_state=0), settled.sample(args.limit, random_state=0)
    kepler, k_whole, k_close = build("kepler", kepler.reset_index(drop=True), kepler_files)
    tess, t_whole, t_close = build("tess", settled.reset_index(drop=True), tess_files)

    y, z = kepler.planet.to_numpy(), tess.planet.to_numpy()
    # All dips of one star stay on the same side of the split.
    fit_rows, held = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(kepler, groups=kepler.star))
    nets = [fit(k_whole[fit_rows], k_close[fit_rows], y[fit_rows], seed=s) for s in range(args.seeds)]
    print("trained on Kepler", flush=True)
    model = trees(kepler.iloc[fit_rows], y[fit_rows])
    on_tess = chance(nets, t_whole, t_close)
    result = {"kepler_training_cases": len(fit_rows), "models": {
        "light curve network": {"kepler_held_out": quality(y[held], chance(nets, k_whole[held], k_close[held])), "tess": quality(z, on_tess)},
        "trees on catalogue numbers": {"kepler_held_out": quality(y[held], model.predict_proba(kepler.iloc[held][NUMBERS])[:, 1]),
                                       "tess": quality(z, model.predict_proba(tess[NUMBERS])[:, 1])}}}
    print(json.dumps(result, indent=2), flush=True)

    # How many TESS examples does it take, starting from the Kepler network and starting from nothing?
    folds = list(GroupKFold(5).split(tess, groups=tess.star))
    sizes = [n for n in (50, 100, 200, 400, 800, 1600) if n <= min(len(a) for a, _ in folds)]
    curve = {"start from Kepler": {0: round(float(np.mean([roc_auc_score(z[b], on_tess[b]) for _, b in folds])), 3)}, "start from nothing": {}, "trees on catalogue numbers": {}}
    for n in sizes:
        scores = {k: [] for k in curve}
        for f, (a, b) in enumerate(folds):
            pick = np.random.default_rng(f).permutation(a)[:n]
            if len(np.unique(z[pick])) < 2:
                continue
            tuned = [fit(t_whole[pick], t_close[pick], z[pick], 15, s, nets[s].state_dict(), 2e-4) for s in range(min(2, args.seeds))]
            fresh = [fit(t_whole[pick], t_close[pick], z[pick], 30, s) for s in range(min(2, args.seeds))]
            scores["start from Kepler"].append(roc_auc_score(z[b], chance(tuned, t_whole[b], t_close[b])))
            scores["start from nothing"].append(roc_auc_score(z[b], chance(fresh, t_whole[b], t_close[b])))
            scores["trees on catalogue numbers"].append(roc_auc_score(z[b], trees(tess.iloc[pick], z[pick]).predict_proba(tess.iloc[b][NUMBERS])[:, 1]))
        for k, v in scores.items():
            curve[k][n] = round(float(np.mean(v)), 3)
        print(n, {k: v[n] for k, v in curve.items()}, flush=True)
    result["tess_auc_by_number_of_tess_examples"] = curve
    (OUT / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    torch.save([n.state_dict() for n in nets], OUT / "dipnet_kepler.pt")

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for (name, points), colour in zip(curve.items(), ("#d94801", "#6baed6", "#969696")):
        x = [max(int(n), 25) for n in points]
        axes[0].plot(x, list(points.values()), "o-", color=colour, label=name)
    axes[0].set(xscale="log", xlabel="TESS examples used (leftmost point: none)", ylabel="AUC on unseen TESS stars", title="What Kepler knowledge is worth on TESS")
    axes[0].legend(fontsize=8)
    for planet, colour, name in ((1, "#d94801", "planets"), (0, "#6baed6", "false alarms")):
        axes[1].plot(np.linspace(-2.5, 2.5, LOCAL), np.median(t_close[z == planet, 0], 0), color=colour, label=f"{name}, first dip")
        axes[1].plot(np.linspace(-2.5, 2.5, LOCAL), np.median(np.abs(t_close[z == planet, 1] - t_close[z == planet, 2]), 0), ":", color=colour, label=f"{name}, odd minus even")
    axes[1].set(xlabel="time from mid-dip (dip lengths)", ylabel="brightness (dip depths)", title="Typical TESS dips")
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(OUT / "transfer.png", dpi=130)

    if args.candidates:
        rows = every[~both & (every.planet < 0)].reset_index(drop=True)
        rows = rows.head(args.limit) if args.limit else rows
        rows, whole, close = build("candidates", rows, tess_files)
        tuned = [fit(t_whole, t_close, z, 15, s, nets[s].state_dict(), 2e-4) for s in range(args.seeds)]
        rows["planet_score"] = chance(tuned, whole, close).round(3)
        rows.sort_values("planet_score", ascending=False)[["toi", "star", "period", "depth", "duration", "log_snr", "planet_score"]].to_csv(OUT / "candidates.csv", index=False)
        print("ranked", len(rows), "open candidates")


if __name__ == "__main__":
    main()
