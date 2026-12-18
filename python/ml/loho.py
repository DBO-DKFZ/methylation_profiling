"""Leave-one-hospital-out (LOHO) validation report.

Scores the LOHO out-of-fold predictions written by ``python -m python.ml.oof --cv loho``: each final pipeline (fixed
config, one per feature source) refit once per hospital on all other hospitals — test clinic included — and applied to
the held-out one. Per feature source, every task metric is computed on each held-out hospital and on the **pooled**
predictions across hospitals, with patient-clustered 95% bootstrap CIs from :func:`ml.evaluate.bootstrap_ci_metrics`.
The pooled row is the headline estimate; the per-hospital rows show the spread across sites and are descriptive (some
hospitals are small, and for the ordinal task not every hospital covers every therapeutic group).

Writes one tidy table per task to ``results/classifier/loho/`` and a per-hospital forest plot per headline metric to
``plots/classifier/loho/``.
"""
import argparse
import logging
from pathlib import Path

import pandas as pd

from ..config import CV_DIR, LOHO_DIR, LOHO_PLOTS
from ..visualization import plot_metric_by_group_forest
from .cv import _derive_groups, _hospital_groups
from .evaluate import _y_pred_y_prob_from_results, bootstrap_ci_metrics
from .features import SOURCE_LABELS
from .tasks import TASKS, Task

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)-5s][%(name)s:%(lineno)d] - %(message)s",
)
logger = logging.getLogger(__name__)

POOLED = 'pooled'

# Display names and chance-level reference lines for the headline metrics drawn as forest plots.
_METRIC_LABELS = {
    'auroc': 'Macro AUROC', 'bal_acc': 'Balanced accuracy', 'f1_macro': 'Macro F1',
    'mae_macro': 'Macro MAE', 'qwk': 'Quadratic weighted κ', 'spearman_rho': 'Spearman ρ',
}
_METRIC_REFS = {'auroc': 0.5, 'qwk': 0.0, 'spearman_rho': 0.0}


def _discover(task: str) -> list[Path]:
    """LOHO prediction files for a task (one per feature source)."""
    return sorted(CV_DIR.glob(f'oof_predictions__{task}__*__loho.csv'))


def _feature_source(path: Path) -> str:
    """Feature source token of an ``oof_predictions__<task>__<features>__...`` filename."""
    return path.stem.split('__')[2]


def loho_metrics(task: Task, paths: list[Path]) -> pd.DataFrame:
    """Per-hospital and pooled metrics with patient-clustered bootstrap CIs for each LOHO prediction file.

    :param task: Task definition (selects metrics and the prediction schema).
    :param paths: LOHO prediction CSVs, one per feature source.
    :return: Tidy frame ``[features, pipeline, hospital, n, metric, value, ci_low, ci_high]``; ``hospital`` is the
        held-out ``hospitalN`` or ``'pooled'``.
    """
    rows = []
    for path in paths:
        df = pd.read_csv(path, index_col='slideId')
        df.index = df.index.astype(str)
        pred_cols = ['prediction'] if task.oof_schema == 'prediction' else [c for c in df if c.startswith('prob_')]
        missing = df[pred_cols].isna().any(axis=1)
        if missing.any():
            logger.warning('%s: dropping %d rows without a prediction.', path.name, int(missing.sum()))
            df = df[~missing]

        hospitals = _hospital_groups(df.index)
        subsets = [(h, df[hospitals == h]) for h in sorted(hospitals.unique())] + [(POOLED, df)]
        for hospital, sub in subsets:
            y_pred, y_prob = _y_pred_y_prob_from_results(sub, task)
            metrics = bootstrap_ci_metrics(task, sub['y_true'].to_numpy(), y_pred, y_prob,
                                           groups=_derive_groups(sub.index).to_numpy())
            for metric, m in metrics.items():
                rows.append({'features': _feature_source(path), 'pipeline': path.stem, 'hospital': hospital,
                             'n': len(sub), 'metric': metric, **m})
            logger.info('[%s] %-8s %-10s n=%-4d %s', task.name, _feature_source(path), hospital, len(sub),
                        ' | '.join(f'{k}={metrics[k]["value"]:.3f}' for k in task.headline_metrics))
    return pd.DataFrame(rows)


def _plot(df: pd.DataFrame, task: Task, plots_dir: Path) -> None:
    """One forest plot per headline metric: held-out hospitals top to bottom, then the pooled estimate."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    hospitals = [h for h in sorted(df['hospital'].unique()) if h != POOLED] + [POOLED]
    # Sample sizes can differ slightly between feature sources (stacking aligns its two inputs); label with the largest.
    n = df.groupby('hospital')['n'].max()
    row_labels = [f'{"Pooled" if h == POOLED else h.replace("hospital", "Hospital ")} (n={n[h]})' for h in hospitals]

    for metric in task.headline_metrics:
        sub = df[df['metric'] == metric]
        series = {}
        for source, s in sub.groupby('features', sort=False):
            s = s.set_index('hospital').reindex(hospitals)
            series[SOURCE_LABELS.get(source, source)] = tuple(
                s[c].to_numpy(dtype=float) for c in ('value', 'ci_low', 'ci_high'))
        out_path = plots_dir / f'loho__{task.name}__{metric}.pdf'
        plot_metric_by_group_forest(
            row_labels, series, xlabel=_METRIC_LABELS.get(metric, metric), separate_last=True,
            ref=_METRIC_REFS.get(metric), out_path=out_path,
        )
        logger.info('[%s] wrote %s', task.name, out_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=list(TASKS), default=None,
                        help='Task to report (default: both).')
    parser.add_argument('--predictions', type=Path, nargs='+', default=None,
                        help='Explicit LOHO prediction files, overriding discovery in CV_DIR. Requires --task.')
    parser.add_argument('--plots-dir', type=Path, default=LOHO_PLOTS)
    args = parser.parse_args()
    if args.predictions and args.task is None:
        parser.error('--predictions requires --task')

    for name in [args.task] if args.task else list(TASKS):
        task = TASKS[name]
        paths = args.predictions or _discover(name)
        if not paths:
            logger.warning('[%s] no LOHO prediction files (oof_predictions__%s__*__loho.csv) in %s — skipping.',
                           name, name, CV_DIR)
            continue
        # Feature-source order follows SOURCE_LABELS (cpg, markers, stacked), so every plot lists them alike.
        order = list(SOURCE_LABELS)
        paths = sorted(paths, key=lambda p: order.index(_feature_source(p)) if _feature_source(p) in order else 99)

        df = loho_metrics(task, paths)
        out = LOHO_DIR / f'loho_metrics__{name}.csv'
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        logger.info('[%s] wrote %s (%d rows)', name, out, len(df))
        _plot(df, task, args.plots_dir)


if __name__ == '__main__':
    main()
