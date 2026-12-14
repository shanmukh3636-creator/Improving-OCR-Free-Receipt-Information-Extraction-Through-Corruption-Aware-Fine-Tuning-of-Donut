from collections import Counter
from rapidfuzz.distance import Levenshtein
from donut_utils import canon, json2token

def _safe(x):
    """Model output that failed to parse becomes an empty dict."""
    return canon(x) if isinstance(x, dict) else {}

def flatten(x, path=""):
    """Nested JSON -> list of (path, value). List index is ignored on purpose."""
    out = []
    if isinstance(x, dict):
        for k, v in x.items():
            out += flatten(v, f"{path}.{k}" if path else k)
    elif isinstance(x, list):
        for v in x:
            out += flatten(v, path)
    else:
        out.append((path, str(x).strip()))
    return out

def _total_price(d):
    t = d.get("total")
    return t.get("total_price") if isinstance(t, dict) else None

def score_one(pred, gt):
    p, g = _safe(pred), _safe(gt)
    pc, gc = Counter(flatten(p)), Counter(flatten(g))
    tp = sum((pc & gc).values())
    fp = sum(pc.values()) - tp
    fn = sum(gc.values()) - tp
    if tp + fp + fn == 0:
        f1 = 1.0
    else:
        f1 = 2 * tp / (2 * tp + fp + fn)
    ed = Levenshtein.normalized_distance(json2token(p, set()), json2token(g, set()))
    gt_total = _total_price(g)
    return {
        "tp": tp, "fp": fp, "fn": fn, "f1": f1,
        "em": float(p == g),
        "ed": ed,
        "total_ok": None if gt_total is None else float(_total_price(p) == gt_total),
    }

def aggregate(scores):
    tp = sum(s["tp"] for s in scores)
    fp = sum(s["fp"] for s in scores)
    fn = sum(s["fn"] for s in scores)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    tot = [s["total_ok"] for s in scores if s["total_ok"] is not None]
    n = len(scores)
    return {
        "n": n,
        "precision": 100 * prec,
        "recall": 100 * rec,
        "micro_f1": 100 * f1,
        "mean_f1": 100 * sum(s["f1"] for s in scores) / n,
        "exact_match": 100 * sum(s["em"] for s in scores) / n,
        "edit_dist": 100 * sum(s["ed"] for s in scores) / n,   # normalized, in %, lower is better
        "total_acc": 100 * sum(tot) / len(tot) if tot else float("nan"),
    }
