import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error
from matplotlib.ticker import MaxNLocator


TITLE_MAP = {
    'Ksat. (est.)      [mm/hr]_1':  'Ksat (SOL_K) – Layer 1',
    'Ksat. (est.)      [mm/hr]_2':  'Ksat (SOL_K) – Layer 2',
    'Bulk Density Moist [g/cc]_1':  'Bulk density (SOL_BD) – Layer 1',
    'Bulk Density Moist [g/cc]_2':  'Bulk density (SOL_BD)  – Layer 2',
    'Ave. AW Incl. Rock Frag_1':    'Available water (SOL_AWC) – Layer 1',
    'Ave. AW Incl. Rock Frag_2':    'Available water (SOL_AWC) – Layer 2',
    'CN2':                          'Curve number (CN2)',
    'SLSUBBSN':                     'Slope length (SLSUBBSN)',
    'HRU_SLP':                      'Average slope (HRU_SLP)',
}

def pretty_base(base: str) -> str:
    key = f'{base}_1'
    if key in TITLE_MAP:
        return re.sub(r'\s*[–-]\s*Layer\s*\d\s*$', '', TITLE_MAP[key])
    return TITLE_MAP.get(base, base)


def compute_metrics(y, yoof):
    rows = []
    for t in y.columns:
        rmse = np.sqrt(mean_squared_error(y[t], yoof[t]))
        std = y[t].std()
        rows.append({'target': t, 'R2_cv': r2_score(y[t], yoof[t]),
                     'RMSE_cv': rmse, 'y_std': std, 'nRMSE': rmse / std})
    return (pd.DataFrame(rows)
            .sort_values('R2_cv', ascending=False).reset_index(drop=True))


def split_tiers(metrics, thresh=0.5):
    """Tách nhóm chuyển được (R²>=thresh) và không chuyển được."""
    high = metrics.loc[metrics.R2_cv >= thresh, 'target'].tolist()
    low = metrics.loc[metrics.R2_cv < thresh, 'target'].tolist()
    return high, low


def plot_overview(metrics, path='figs/eval_overview.png', thresh=0.5):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, max(4, .4 * len(metrics))), sharey=True)

    labels = [pretty_base(t) for t in metrics.target]

    ax[0].barh(labels, metrics.R2_cv, color='#2c7fb8')
    ax[0].axvline(thresh, ls='--', c='r')
    ax[0].set_title('(a) Cross-validated R²', fontweight='bold', fontsize=13); ax[0].invert_yaxis()

    ax[1].barh(labels, metrics.nRMSE, color='#de2d26')
    ax[1].tick_params(axis='y', left=False, labelleft=False)
    ax[1].axvline(1, ls='--', c='k')
    ax[1].set_title('(b) Normalized RMSE (RMSE / std(y))', fontweight='bold', fontsize=13); ax[1].invert_yaxis()

    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_pred_vs_actual(y, yoof, targets, path='figs/eval_pva.png'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    axes = np.atleast_1d(plt.subplots(1, len(targets), figsize=(4 * len(targets), 4))[1])
    fig = axes[0].figure
    for t, ax in zip(targets, axes):
        ax.scatter(y[t], yoof[t], s=10, alpha=.4, color='#2c7fb8')
        lo, hi = y[t].min(), y[t].max()
        ax.plot([lo, hi], [lo, hi], 'r--')
        ax.set_title(f'{t[:18]}\nR²={r2_score(y[t], yoof[t]):.2f}', fontsize=9)
        ax.set_xlabel('thực tế'); ax.set_ylabel('dự đoán (OOF)')
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_residuals(y, yoof, targets, path='figs/eval_resid.png'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    axes = np.atleast_1d(plt.subplots(1, len(targets), figsize=(4 * len(targets), 4))[1])
    fig = axes[0].figure
    for t, ax in zip(targets, axes):
        ax.scatter(yoof[t], y[t] - yoof[t], s=10, alpha=.4, color='#31a354')
        ax.axhline(0, c='r', ls='--')
        ax.set_title(t[:18], fontsize=9)
        ax.set_xlabel('dự đoán'); ax.set_ylabel('phần dư')
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_target_detail(y, yoof, targets, path='figs/eval_detail.png'):
    """Per property: predicted-vs-calibrated, residual, residual hist. Layers by color+marker."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    groups = {}
    for t in targets:
        m = re.search(r'_(\d)$', t)
        base = t[:m.start()] if m else t
        groups.setdefault(base, []).append(t)
    bases = list(groups)
    colors  = {'1': '#2c7fb8', '2': '#e6812a', None: '#2c7fb8'}
    markers = {'1': 'o',       '2': 'x',       None: 'o'}
    lstyles = {'1': '-',       '2': '--',      None: '-'}
    n = len(bases)
    fig, axes = plt.subplots(n, 3, figsize=(13, 3.6 * n), constrained_layout=True)
    axes = np.array(axes).reshape(n, 3)
    for i, base in enumerate(bases):
        a, b, c = axes[i]
        vals, r2s = [], []
        for t in groups[base]:
            m = re.search(r'_(\d)$', t); lay = m.group(1) if m else None
            col = colors.get(lay, '#2c7fb8'); mk = markers.get(lay, 'o'); ls = lstyles.get(lay, '-')
            pred, act = yoof[t], y[t]; res = act - pred
            a.scatter(act, pred, s=14, alpha=.4, color=col, marker=mk,
                      label=(f'layer {lay}' if lay else None))
            b.scatter(pred, res, s=14, alpha=.4, color=col, marker=mk)
            c.hist(res, bins=30, histtype='step', color=col, lw=1.6, ls=ls)
            vals += [act.min(), act.max()]; r2s.append(f'{r2_score(act, pred):.2f}')
        lo, hi = min(vals), max(vals)
        a.plot([lo, hi], [lo, hi], 'r--', lw=1)
        b.set_title(f'{pretty_base(base)}   R² = {", ".join(r2s)}', fontsize=13, fontweight='bold')
        a.set_xlabel('Calibrated'); a.set_ylabel('Predicted (OOF)')
        b.axhline(0, c='r', ls='--'); b.set_xlabel('Predicted'); b.set_ylabel('Residual')
        c.axvline(0, c='r', ls='--'); c.set_xlabel('Residual'); c.set_ylabel('Frequency')
        for ax in (a, b, c):
            ax.xaxis.set_major_locator(MaxNLocator(6))
            ax.tick_params(axis='x', labelrotation=30, labelsize=8)
        if len(groups[base]) > 1:
            a.legend(fontsize=8)
    fig.savefig(path, dpi=120, bbox_inches='tight'); plt.close(fig)


def plot_export_distribution(y_train, out_pred, targets, ncol=3, path='figs/eval_export_dist.png'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    nrow = int(np.ceil(len(targets) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.4 * nrow))
    axes = np.array(axes).reshape(-1)
    for ax, t in zip(axes, targets):
        ax.hist(y_train[t], bins=25, density=True, alpha=.5, label='hiệu chỉnh', color='#2c7fb8')
        ax.hist(out_pred[t], bins=25, density=True, alpha=.5, label='xuất', color='#de2d26')
        ax.set_title(t[:20], fontsize=9); ax.legend(fontsize=8)
    for ax in axes[len(targets):]:
        ax.axis('off')
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)

import re

def plot_pred_vs_actual_layers(y, yoof, targets, ncol=3, path='figs/eval_pva_layers.png'):
    """Chồng các tầng (_1,_2) của cùng tính chất vào một bảng, đổi màu theo tầng."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    groups = {}
    for t in targets:                                   # gộp theo tên gốc (bỏ _số)
        m = re.search(r'_(\d)$', t)
        base = t[:m.start()] if m else t
        groups.setdefault(base, []).append(t)
    bases = list(groups)
    colors = {'1': '#2c7fb8', '2': '#e6812a', None: '#2c7fb8'}
    nrow = int(np.ceil(len(bases) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.6 * nrow))
    axes = np.array(axes).reshape(-1)
    for ax, base in zip(axes, bases):
        vals = []
        for t in groups[base]:
            m = re.search(r'_(\d)$', t); lay = m.group(1) if m else None
            ax.scatter(y[t], yoof[t], s=10, alpha=.4, color=colors.get(lay, '#2c7fb8'),
                       label=(f'Layer {lay}' if lay else None))
            vals += [y[t].min(), y[t].max()]
        lo, hi = min(vals), max(vals)
        ax.plot([lo, hi], [lo, hi], 'r--')
        r2s = ', '.join(f'{r2_score(y[t], yoof[t]):.2f}' for t in groups[base])
        ax.set_title(f'{base[:20]}  R²={r2s}', fontsize=9)
        ax.set_xlabel('Actual'); ax.set_ylabel('Predict')
        if len(groups[base]) > 1:
            ax.legend(fontsize=8)
    for ax in axes[len(bases):]:
        ax.axis('off')
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)