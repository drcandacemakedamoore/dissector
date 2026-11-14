"""Participant-level confidence intervals for the per-scan segmentation scores.

Alternative to the CI method in ../morr_graphs/*.ipynb, which used a
t-interval over scan volumes (stacks) and so treated repeated stacks,
sessions and augmented copies of the same participant as independent.

Here the statistical unit is the participant:

- Scores are still built exactly as before: per muscle per scan volume,
  then an unweighted mean over muscles gives one score per volume. The
  point estimate (mean over volumes) is therefore unchanged.
- The 95% CI is a participant-level cluster bootstrap: participants are
  resampled with replacement and all of a sampled participant's volumes
  are kept, then the percentile interval of the resampled means is used.
- As a sensitivity check, a t-interval over per-participant means
  (df = n_participants - 1) is also reported.
- Paired comparisons (e.g. base algorithm vs. its SAM-refined variant) are
  bootstrapped the same way on per-volume differences matched by scan id.
"""
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

N_BOOT = 10_000
SEED = 0

# ── Scan ids: identical to get_scan_id() in ../morr_graphs/completed_ci_graphs.ipynb
_SCAN_RE = re.compile(r'([A-Za-z]+\d+_\d+)_(?:WATER|FATFRACTION)_stack(\d+)')
_SCAN_RE_PATH = re.compile(r'[\\/]([A-Za-z]+\d+_\d+)[\\/]SegmentationMasks[\\/]combined_gt_stack(\d+)')


def get_scan_id(d):
    """Return a Series of unique per-row scan ids ('SUBJECT_stackN')."""
    if 'subject' in d.columns and 'stack' in d.columns:
        return d['subject'].astype(str) + '_stack' + d['stack'].astype(str)

    first_col = d.columns[0]
    if first_col != 'Unnamed: 0':
        return d[first_col].astype(str)

    for col in ('pred_label', 'pred_file', 'image', 'gt_path'):
        if col in d.columns:
            matches = d[col].astype(str).apply(
                lambda s: _SCAN_RE.search(s) or _SCAN_RE_PATH.search(s))
            if matches.notna().any():
                return matches.apply(lambda m: f'{m.group(1)}_stack{m.group(2)}' if m else None)

    return d[first_col].astype(str)  # last-resort fallback


# ── Participant ids ──────────────────────────────────────────────────────────
# MyoSegmenTUM / Pathological: 'HV001_1_stack1'               -> 'HV001'
#   (HV001_1, HV001_2, HV001_3 are repeat sessions of one participant)
# Augmented:                   'HV001_1_stack1_augmented000'  -> 'HV001'
# AIPS ('01', '02', ...) and Sheffield ('Aug_1', 'Aug_2', ...) are already
# one row per participant, so the scan id is used as-is.
_PARTICIPANT_RE = re.compile(r'^([A-Za-z]+\d+)_')


def participant_id(scan_id):
    m = _PARTICIPANT_RE.match(str(scan_id))
    return m.group(1) if m else str(scan_id)


def per_scan_scores(folder, metric="dice", drop_left=False):
    """Mean over muscles for each scan volume, indexed by scan id.

    Same computation as per_subject_dice() / per_subject_jaccard() in
    ../morr_graphs; only the suffix of the metric columns changes.
    """
    suffix = f"_{metric}"
    files = glob.glob(os.path.join(folder, "df_*.csv"))
    merged = None
    for f in files:
        d = pd.read_csv(f)
        cols = [c for c in d.columns if c.endswith(suffix)]
        if drop_left:
            cols = [c for c in cols if not c[:-len(suffix)].endswith(("_L", "_left"))]
        if not cols:
            continue
        sub = d[cols].copy()
        sub.index = get_scan_id(d)
        merged = sub if merged is None else merged.join(sub, how="outer")
    if merged is None or merged.empty:
        return pd.Series(dtype=float)
    return merged.mean(axis=1).dropna()


def _cluster_bootstrap_means(vals, groups, n_boot=N_BOOT, seed=SEED):
    """Means over volumes after resampling whole participants with replacement."""
    df = pd.DataFrame({"v": np.asarray(vals, dtype=float), "g": np.asarray(groups)})
    agg = df.groupby("g")["v"].agg(["sum", "count"])
    sums, counts = agg["sum"].to_numpy(), agg["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(agg), size=(n_boot, len(agg)))
    return sums[idx].sum(axis=1) / counts[idx].sum(axis=1)


def summarize(vals, n_boot=N_BOOT, seed=SEED):
    """Point estimate plus three 95% CIs for one (algorithm, dataset) cell.

    Returns a dict with:
      mean                         mean over scan volumes (as in the original figures)
      boot_lo, boot_hi             participant-level cluster bootstrap (new method)
      t_part_lo, t_part_hi         t-interval over per-participant means (sensitivity)
      t_scan_lo, t_scan_hi         original t-interval over scan volumes (for comparison)
      n_scans, n_participants
    """
    vals = pd.Series(vals).dropna()
    groups = np.array([participant_id(s) for s in vals.index])
    n_scans = len(vals)
    n_part = len(set(groups))
    mean = vals.mean()

    sem = vals.std(ddof=1) / np.sqrt(n_scans)
    hw_scan = stats.t.ppf(0.975, n_scans - 1) * sem

    part_means = vals.groupby(groups).mean()
    if n_part >= 2:
        hw_part = stats.t.ppf(0.975, n_part - 1) * part_means.std(ddof=1) / np.sqrt(n_part)
        boot = _cluster_bootstrap_means(vals.to_numpy(), groups, n_boot, seed)
        boot_lo, boot_hi = np.percentile(boot, [2.5, 97.5])
    else:
        hw_part = boot_lo = boot_hi = np.nan

    return {
        "mean": mean,
        "boot_lo": boot_lo, "boot_hi": boot_hi,
        "t_part_lo": part_means.mean() - hw_part, "t_part_hi": part_means.mean() + hw_part,
        "t_scan_lo": mean - hw_scan, "t_scan_hi": mean + hw_scan,
        "n_scans": n_scans, "n_participants": n_part,
    }


def paired_difference(base_vals, variant_vals, n_boot=N_BOOT, seed=SEED):
    """Mean of (variant - base) over scans present in both, with a participant-level
    cluster bootstrap 95% CI. Returns dict(delta, lo, hi, n_scans, n_participants)."""
    common = base_vals.index.intersection(variant_vals.index)
    diff = (variant_vals.loc[common] - base_vals.loc[common]).dropna()
    groups = np.array([participant_id(s) for s in diff.index])
    boot = _cluster_bootstrap_means(diff.to_numpy(), groups, n_boot, seed)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"delta": diff.mean(), "lo": lo, "hi": hi,
            "n_scans": len(diff), "n_participants": len(set(groups))}


def compute_cells(raw_folders, algos, datasets, metric="dice"):
    """summarize() for every (algo, dataset) with data. Returns (ci, scores, missing)."""
    ci, scores, missing = {}, {}, []
    for algo in algos:
        for ds in datasets:
            folder = raw_folders.get(algo, {}).get(ds)
            if folder is None or not os.path.isdir(folder):
                missing.append((algo, ds, folder))
                continue
            vals = per_scan_scores(folder, metric, drop_left=(ds == "AIPS"))
            if len(vals) < 2:
                missing.append((algo, ds, f'{folder} (n={len(vals)}, need >=2 for a CI)'))
                continue
            scores[(algo, ds)] = vals
            ci[(algo, ds)] = summarize(vals)
    return ci, scores, missing


def print_cells(ci, missing=()):
    print(f'{"algorithm":26s} {"dataset":14s} {"scans":>5s} {"ppl":>4s} {"mean":>6s}  '
          f'{"old t (scans)":>15s}  {"cluster boot":>15s}  {"t (ppl means)":>15s}')
    for (algo, ds), s in ci.items():
        print(f'{algo:26s} {ds:14s} {s["n_scans"]:5d} {s["n_participants"]:4d} {s["mean"]:6.3f}  '
              f'[{s["t_scan_lo"]:.3f}, {s["t_scan_hi"]:.3f}]  '
              f'[{s["boot_lo"]:.3f}, {s["boot_hi"]:.3f}]  '
              f'[{s["t_part_lo"]:.3f}, {s["t_part_hi"]:.3f}]')
    if missing:
        print(f'\n{len(missing)} (algorithm, dataset) combo(s) skipped:')
        for algo, ds, why in missing:
            print(f'  {algo:26s} {ds:14s} {why}')


def cells_to_frame(ci, **extra):
    rows = [{"algorithm": a, "dataset": d, **extra, **s} for (a, d), s in ci.items()]
    return pd.DataFrame(rows)


def asymmetric_yerr(ci, keys):
    """Matplotlib yerr ([[below], [above]]) from the bootstrap interval."""
    return np.array([[ci[k]["mean"] - ci[k]["boot_lo"] for k in keys],
                     [ci[k]["boot_hi"] - ci[k]["mean"] for k in keys]])
