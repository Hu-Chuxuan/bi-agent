"""Scoring of a predicted result table against the ground truth of a BI-Bench case.

A prediction is correct if it matches any of the case's ground-truth tables:

- Shape: the prediction must have the same shape as the ground truth. The one
  exception is a single-value ground truth, which accepts a single-value
  prediction (a scalar, a one-element Series, or a 1x1 table) only.
- Cells: the cells must match one-to-one, in any order (so rows and columns may
  be permuted). All rows are compared.
- Numbers match if np.isclose(gt, pred, rtol=1e-3, atol=1e-2). Display formatting
  is removed first: currency symbols (any Unicode currency sign, e.g. $ € £ ¥ ₹),
  thousands separators ("1,234.5"), and a percent sign ("12%" -> 0.12).
- Other cells match if they parse to the same date (pd.to_datetime) or are the
  same string after stripping whitespace.
- Missing values (None, NaN, +/-inf, and the strings in MISSING_STRINGS) are
  scored as 0.
"""

import datetime
import math
import re
import unicodedata
import warnings
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterable
from functools import lru_cache
from multiprocessing import Process, Queue
from queue import Empty

import numpy as np
import pandas as pd

RTOL, ATOL = 1e-3, 1e-2
MISSING_STRINGS = {"", "na", "n/a", "nan", "null", "none", "-", "--"}
_THOUSANDS = re.compile(r"^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$")


def _is_scalar(val):
    return not isinstance(val, Iterable) or isinstance(val, (str, bytes))


def _is_missing(x) -> bool:
    if x is None:
        return True
    if isinstance(x, str) and x.strip().lower() in MISSING_STRINGS:
        return True
    try:
        if pd.isna(x):
            return True
    except (TypeError, ValueError):
        pass
    try:
        return math.isinf(float(x))
    except (TypeError, ValueError, OverflowError):
        return False


def _parse_number(val):
    """The cell as a float, or None if it is not a number (after removing formatting)."""
    if not isinstance(val, str):
        try:
            return float(val)
        except (TypeError, ValueError, OverflowError):
            return None
    s = val.strip()
    try:
        return float(s)
    except ValueError:
        pass
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Sc").strip()
    percent = s.endswith("%")
    if percent:
        s = s[:-1].strip()
    if _THOUSANDS.match(s):
        s = s.replace(",", "")
    try:
        x = float(s)
    except ValueError:
        return None
    return x / 100 if percent else x


@lru_cache(maxsize=None)
def _parse_date_str(s: str):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ts = pd.to_datetime(s)
    except Exception:
        return None
    return None if pd.isna(ts) else ts


def _canonical(val):
    """(kind, value) with kind in {"num", "date", "str"}; missing values become ("num", 0.0)."""
    if _is_scalar(val) and _is_missing(val):
        return ("num", 0.0)
    x = _parse_number(val)
    if x is not None:
        return ("num", x)
    if isinstance(val, (datetime.date, np.datetime64)):
        ts = pd.Timestamp(val)
        if not pd.isna(ts):
            return ("date", ts)
    if isinstance(val, str):
        ts = _parse_date_str(val.strip())
        if ts is not None:
            return ("date", ts)
    return ("str", str(val).strip())


def _cells_match(gt_cells, pred_cells) -> bool:
    """One-to-one match of two equally sized lists of cells, in any order.

    Ground-truth cells are matched in order. A number takes the closest unused
    predicted number within tolerance (only the nearest value on each side can be
    the closest one that is within tolerance); dates and strings need an equal
    unused predicted cell.
    """
    if len(gt_cells) != len(pred_cells):
        return False
    pred = [_canonical(v) for v in pred_cells]
    pred_nums = sorted(v for k, v in pred if k == "num")
    pred_other = Counter(c for c in pred if c[0] != "num")
    for v in gt_cells:
        kind, a = _canonical(v)
        if kind != "num":
            if pred_other[(kind, a)] <= 0:
                return False
            pred_other[(kind, a)] -= 1
            continue
        j = bisect_left(pred_nums, a)
        best = None
        for k in (j - 1, j):
            if 0 <= k < len(pred_nums):
                b = pred_nums[k]
                # np.isclose(a, b, rtol, atol): |a - b| <= atol + rtol * |b|
                if abs(a - b) <= ATOL + RTOL * abs(b) and (best is None or abs(a - b) < abs(a - pred_nums[best])):
                    best = k
        if best is None:
            return False
        pred_nums.pop(best)
    return True


def _sorted_df(df):
    return df.copy().sort_values(
        by=list(df.columns), key=lambda col: col.astype(str), kind="mergesort"
    ).reset_index(drop=True)


def compare_dataframes(gt_list, pred) -> bool:
    for gt in gt_list:
        if gt.shape == (1, 1):
            pred_cells = pred.values.flatten().tolist()
            if len(pred_cells) == 1 and _cells_match([gt.iloc[0, 0]], pred_cells):
                return True
            continue
        if gt.shape != pred.shape:
            continue
        gt_cells = _sorted_df(gt).values.flatten().tolist()
        pred_cells = _sorted_df(pred).values.flatten().tolist()
        if _cells_match(gt_cells, pred_cells):
            return True
    return False


def _compare_worker(gt_list, result, q):
    try:
        q.put(compare_dataframes(gt_list, result))
    except Exception:
        q.put(False)


def compare_with_timeout(gt_list, result, timeout=600) -> bool:
    # The worker is a module-level function so the process also starts under the
    # "spawn" start method (the default on macOS).
    q = Queue()
    p = Process(target=_compare_worker, args=(gt_list, result, q))
    p.start()
    p.join(timeout)
    if p.is_alive():
        print("[WARNING] Comparison timed out.")
        p.terminate()
        p.join()
        return False
    try:
        return q.get(timeout=5)
    except Empty:  # the comparison process died without reporting
        print("[WARNING] Comparison process failed.")
        return False
