"""evaluate.py — метрики для LegalDocumentAgent.

Запуск:
    python evaluate.py
    python evaluate.py --synthetic 30     # + сгенерировать по 30 на класс
"""
import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

# --- подключаем агента и данные ---
from agent2 import LegalDocumentAgent            # <- поправьте имя модуля
from data import data as DATA, live_data as LIVE_DATA

try:
    from synthetic_data import generate_synthetic, DOCUMENT_TYPES as SYNTH_TYPES
    HAS_SYNTH = True
except Exception as e:
    HAS_SYNTH = False
    print(f"[warn] synthetic_data недоступен: {e}")


def build_datasets(n_per_class: int):
    datasets = {
        "data": (DATA["text"], DATA["label"]),
        "live_data": (LIVE_DATA["text"], LIVE_DATA["label"]),
    }
    if n_per_class and HAS_SYNTH:
        avoid = list(DATA["text"]) + list(LIVE_DATA["text"])

        # 1) чистая синтетика без аугментаций — проверка «идеальных» шаблонов
        clean = generate_synthetic(
            n_per_class=n_per_class,
            seed=42,
            aug_prob=0.0,
            avoid=avoid,
        )
        datasets["synthetic_clean"] = (clean["text"].tolist(), clean["label"].tolist())

        # 2) синтетика с шумом/обрезкой — стресс-тест
        noisy = generate_synthetic(
            n_per_class=n_per_class,
            seed=42,
            aug_prob=0.6,
            avoid=avoid + clean["text"].tolist(),
        )
        datasets["synthetic_noisy"] = (noisy["text"].tolist(), noisy["label"].tolist())
    return datasets

JSON_STATS = {"total": 0, "valid": 0}


def _is_valid_json(text: str) -> bool:
    if not isinstance(text, str):
        return False
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("json"):
            t = t[4:]
    s, e = t.find("{"), t.rfind("}")
    if s == -1 or e == -1 or e <= s:
        return False
    try:
        json.loads(t[s:e + 1])
        return True
    except json.JSONDecodeError:
        return False


_ORIG_SAFE = LegalDocumentAgent.__dict__["_safe_parse_json"].__func__


def _wrapped_safe(text: str) -> dict:
    JSON_STATS["total"] += 1
    if _is_valid_json(text):
        JSON_STATS["valid"] += 1
    return _ORIG_SAFE(text)


LegalDocumentAgent._safe_parse_json = staticmethod(_wrapped_safe)


def run_on_dataset(agent, texts, labels, warmup=True):
    if warmup and texts:
        try:
            agent.analyze(texts[0])  # не учитываем в метриках
        except Exception:
            pass

    results = []
    for text, y_true in zip(texts, labels):
        t0 = time.perf_counter()
        err = err_kind = None
        try:
            res = agent.analyze(text)
            y_pred = res["document_type"]
            fields = res["fields"]
        except ValueError as e:
            y_pred = fields = None
            # отличаем фильтр инъекций от других ValueError
            if "инструкции" in str(e).lower():
                err_kind = "injection_fp"
            else:
                err_kind = "value_error"
            err = f"ValueError: {e}"
        except Exception as e:
            y_pred = fields = None
            err_kind = type(e).__name__
            err = f"{type(e).__name__}: {e}"

        results.append({
            "y_true": y_true,
            "y_pred": y_pred,
            "fields": fields,
            "time": time.perf_counter() - t0,
            "error": err,
            "error_kind": err_kind,
        })
    return results



def classification_metrics(results, labels_set):
    y_true = [r["y_true"] for r in results]
    y_pred = [r["y_pred"] if r["y_pred"] is not None else "__ERROR__"
              for r in results]

    present = [l for l in labels_set if l in set(y_true) | set(y_pred)]
    present += [l for l in set(y_true) | set(y_pred) if l not in labels_set]

    acc = accuracy_score(y_true, y_pred)
    macro = f1_score(y_true, y_pred, labels=present,
                     average="macro", zero_division=0)
    micro = f1_score(y_true, y_pred, labels=present,
                     average="micro", zero_division=0)
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=present, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=present)
    report = classification_report(
        y_true, y_pred, labels=present, zero_division=0, digits=3
    )
    return {
        "accuracy": float(acc),
        "macro_f1": float(macro),
        "micro_f1": float(micro),
        "labels": present,
        "per_class": {
            lab: {"precision": float(p[i]), "recall": float(r[i]),
                  "f1": float(f1[i]), "support": int(sup[i])}
            for i, lab in enumerate(present)
        },
        "confusion_matrix": cm.tolist(),
        "report": report,
    }


def time_metrics(results):
    ts = sorted(r["time"] for r in results)
    if not ts:
        return {}
    n = len(ts)
    return {
        "median": float(statistics.median(ts)),
        "mean": float(statistics.mean(ts)),
        "p95": float(ts[min(n - 1, int(0.95 * n))]),
        "p99": float(ts[min(n - 1, int(0.99 * n))]),
        "min": float(ts[0]),
        "max": float(ts[-1]),
        "count": n,
    }


def error_summary(results):
    kinds = Counter(r["error_kind"] for r in results if r["error_kind"])
    errors = sum(1 for r in results if r["error"] is not None)
    inj_fp = kinds.get("injection_fp", 0)
    return {
        "errors_total": errors,
        "errors_by_kind": dict(kinds),
        "clean_injection_fpr": inj_fp / len(results) if results else 0.0,
    }


def field_fill_proxy(results, agent):
    """Proxy-метрика без эталона: доля непустых полей по предсказанному типу."""
    out = {}
    by_type = defaultdict(list)
    for r in results:
        if r["y_pred"] and r["fields"]:
            by_type[r["y_pred"]].append(r)

    for doc_type, subset in by_type.items():
        schema = agent.FIELD_SCHEMA.get(doc_type, [])
        if not schema:
            continue
        stat = {}
        for f in schema:
            filled = sum(1 for r in subset if r["fields"].get(f) is not None)
            stat[f] = {
                "filled": filled,
                "total": len(subset),
                "filled_rate": filled / len(subset),
            }
        out[doc_type] = stat
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", type=int, default=0,
                    help="N примеров на класс (0 — не генерировать)")
    ap.add_argument("--out", default="metrics_output")
    args = ap.parse_args()

    agent = LegalDocumentAgent()
    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)

    datasets = build_datasets(args.synthetic)

    if args.synthetic and HAS_SYNTH:
        try:
            synth = generate_synthetic(n_per_class=args.synthetic, seed=42)
            datasets["synthetic"] = (synth["text"].tolist(), synth["label"].tolist())
        except Exception as e:
            print(f"[warn] synthetic failed: {e}")

    summary_rows = []
    all_metrics = {}

    for name, (texts, labels) in datasets.items():
        print(f"\n=== {name}: {len(texts)} документов ===")
        json_before = dict(JSON_STATS)

        results = run_on_dataset(agent, texts, labels)
        clf = classification_metrics(results, agent.DOCUMENT_TYPES)
        tm = time_metrics(results)
        errs = error_summary(results)

        set_json = {
            "total": JSON_STATS["total"] - json_before["total"],
            "valid": JSON_STATS["valid"] - json_before["valid"],
        }
        set_json["rate"] = (set_json["valid"] / set_json["total"]
                            if set_json["total"] else None)

        all_metrics[name] = {
            "n": len(texts),
            "classification": clf,
            "time": tm,
            "errors": errs,
            "json_validity": set_json,
            "field_fill_proxy": field_fill_proxy(results, agent),
        }

        print(f"Accuracy={clf['accuracy']:.3f} | "
              f"Macro-F1={clf['macro_f1']:.3f} | "
              f"Micro-F1={clf['micro_f1']:.3f}")
        print(f"Time: median={tm['median']:.2f}s, "
              f"p95={tm['p95']:.2f}s, max={tm['max']:.2f}s")
        print(f"Errors: {errs['errors_total']} "
              f"(clean injection FPR={errs['clean_injection_fpr']:.3f})")
        if set_json["rate"] is not None:
            print(f"JSON validity: {set_json['rate']:.3f} "
                  f"({set_json['valid']}/{set_json['total']})")
        print(clf["report"])

        summary_rows.append({
            "dataset": name,
            "n": len(texts),
            "accuracy": clf["accuracy"],
            "macro_f1": clf["macro_f1"],
            "micro_f1": clf["micro_f1"],
            "errors_total": errs["errors_total"],
            "clean_injection_fpr": errs["clean_injection_fpr"],
            "median_time_s": tm["median"],
            "p95_time_s": tm["p95"],
            "json_validity": set_json["rate"],
        })

    all_metrics["overall"] = {
        "json_validity": {
            "total": JSON_STATS["total"],
            "valid": JSON_STATS["valid"],
            "rate": (JSON_STATS["valid"] / JSON_STATS["total"]
                     if JSON_STATS["total"] else None),
        },
    }

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)
    pd.DataFrame(summary_rows).to_csv(out_dir / "summary.csv", index=False)

    print(f"\nСохранено: {out_dir / 'metrics.json'}, {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()