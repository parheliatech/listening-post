"""Classifier accuracy on the labelled simulator corpus, bucketed by measured SNR (SPEC §10, §12.4).

Floors sit one miss below the measured accuracy on 2026-11-26 (38/38 correct at ≥ 15 dB, 8/8 at
10–15 dB). They are regression floors: raise them as the
extractor improves, never lower them to make a change pass.
"""
from collections import defaultdict

import pytest

from corpus import CASES, run_case

LEVELS = (None, -70.0, -75.0)
FLOORS = {"≥15 dB": {"class": 0.97, "mode": 0.97}, "10–15 dB": {"class": 0.85, "mode": 0.85}}


def _bucket(snr):
    if snr is None or snr < 10:
        return "<10 dB"
    return "≥15 dB" if snr >= 15 else "10–15 dB"


@pytest.fixture(scope="module")
def results():
    rows = []
    for lv in LEVELS:
        for c in CASES:
            f, r = run_case(c, lv)
            rows.append({"case": c.label, "level": lv, "snr": f["spectrum"].get("snr_db"), "class": r["class"],
                         "best": r.get("best"), "ok_class": r["class"] == c.cls, "ok_mode": r.get("best") in c.names})
    return rows


def test_accuracy_per_snr_bucket(results):
    by = defaultdict(list)
    for r in results:
        by[_bucket(r["snr"])].append(r)
    report = []
    for b, rows in sorted(by.items()):
        acc_c = sum(r["ok_class"] for r in rows) / len(rows)
        acc_m = sum(r["ok_mode"] for r in rows) / len(rows)
        report.append(f"{b}: n={len(rows)} class {acc_c:.2f} mode {acc_m:.2f}")
        wrong = [f"{r['case']}@{r['level']}→{r['best'] or r['class']}" for r in rows if not r["ok_mode"]]
        if wrong:
            report.append("   misses: " + ", ".join(wrong))
    msg = "\n".join(report)
    for b, fl in FLOORS.items():
        rows = by.get(b, [])
        assert rows, f"no cases landed in {b}\n{msg}"
        assert sum(r["ok_class"] for r in rows) / len(rows) >= fl["class"], msg
        assert sum(r["ok_mode"] for r in rows) / len(rows) >= fl["mode"], msg
    print(msg)


def test_clean_corpus_is_all_correct(results):
    clean = [r for r in results if r["level"] is None]
    wrong = [(r["case"], r["best"]) for r in clean if not r["ok_mode"]]
    assert not wrong, wrong
