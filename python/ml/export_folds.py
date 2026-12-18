"""Export the CV split to ``cv_folds__<task>.csv`` (patient-stratified k-fold) or ``cv_folds__loho.csv``
(leave-one-hospital-out).

The k-fold filename carries the task because classification and ordinal use different targets (and different sample
sets) and therefore land samples in different folds. The leave-one-hospital-out split is task-independent — fold ``k``
is the ``k``-th hospital for every task — so it is written once, over the classification sample set (a superset of the
ordinal one), with the held-out hospital alongside the fold index. The R-side per-fold CNV burden and Horvath EAA
pipelines (and Python's :class:`ml.features.markers.MarkerFeatures`) read these files to align with the splits used
internally by :func:`ml.cv.run_cv`.
"""
import argparse
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ..config import CV_DIR, RANDOM_STATE
from .cv import _cv_splits
from .features import CpGFeatures
from .tasks import TASKS

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)-5s][%(name)s:%(lineno)d] - %(message)s",
)
logger = logging.getLogger(__name__)


def export_folds(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    out_path: Optional[Path] = None,
    cv_scheme: str = 'kfold',
) -> pd.DataFrame:
    """Materialise the same splits :func:`ml.cv.run_cv` uses for a task.

    Both go through :func:`ml.cv._cv_splits`, so the exported folds match the CV loop's bit-for-bit.

    :param X: Feature matrix indexed by ``slideId``.
    :param y: Target aligned to X.
    :param n_splits: Number of CV folds (``cv_scheme='kfold'`` only).
    :param out_path: If given, write the assignments as CSV.
    :param cv_scheme: ``'kfold'`` or ``'loho'``.
    :return: DataFrame indexed by slide ID with a ``val_fold`` column, plus the held-out ``hospital`` for ``'loho'``.
    """
    val_fold = pd.Series(-1, index=X.index, name='val_fold', dtype=int)
    hospital = pd.Series(None, index=X.index, name='hospital', dtype=object)
    for fold, (_, val_idx, held_out) in enumerate(_cv_splits(X, y, cv_scheme, n_splits)):
        val_fold.iloc[val_idx] = fold
        hospital.iloc[val_idx] = held_out

    assert (val_fold >= 0).all(), 'every sample must land in exactly one validation fold'

    out = val_fold.to_frame() if cv_scheme == 'kfold' else pd.concat([val_fold, hospital], axis=1)
    logger.info('Fold sizes (val):\n%s', out['val_fold'].value_counts().sort_index().to_string())

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(out_path, index_label='slideId')
        logger.info('Fold assignments saved to %s.', out_path)

    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=list(TASKS), default='classification',
                        help='Task whose k-fold split to export. Ignored for --cv loho, which is task-independent.')
    parser.add_argument('--cv', choices=['kfold', 'loho'], default='kfold',
                        help='kfold: patient-stratified 5-fold split of the training cohort -> cv_folds__<task>.csv. '
                             'loho: leave-one-hospital-out over every hospital (test clinic included) -> '
                             'cv_folds__loho.csv.')
    parser.add_argument('--out', type=Path, default=None,
                        help='Output CSV path (default: <CV_DIR>/cv_folds__<task|loho>.csv).')
    args = parser.parse_args()

    np.random.seed(RANDOM_STATE)
    if args.cv == 'loho':
        # Classification covers every IM/NIM/NV sample, so its sample set contains the ordinal one.
        X, y = CpGFeatures(split='all').load(TASKS['classification'])
        default_out = CV_DIR / 'cv_folds__loho.csv'
    else:
        X, y = CpGFeatures().load(TASKS[args.task])
        default_out = CV_DIR / f'cv_folds__{args.task}.csv'
    export_folds(X, y, out_path=args.out or default_out, cv_scheme=args.cv)


if __name__ == '__main__':
    main()
