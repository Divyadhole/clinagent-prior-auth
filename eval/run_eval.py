"""Ablation over all variants on data/cases.jsonl -> reports/results.jsonl + reports/eval_report.md

Usage: python -m eval.run_eval [--variants full single_rag ...] [--limit N]
"""
import argparse
import json
from collections import Counter, defaultdict

import numpy as np

from clinagent import config
from clinagent.graph import citation_problems, run
from eval.stats import bootstrap_ci, mcnemar_exact

VARIANTS = ["single_no_rag", "single_rag", "multi_no_judge", "full"]
REPORTS = config.ROOT / "reports"


def tag_failure(case, out) -> str | None:
    """First-fault attribution, in pipeline order (refine by reading LangSmith traces)."""
    review = out.get("review") or {}
    pred = {f["criterion"]: f["status"] for f in review.get("findings", [])}
    if out.get("plan", {}).get("service") != case["service"]:
        return "planner_misroute"
    if "chunks" in out and not out["chunks"]:
        return "retrieval_miss"
    wrong = [k for k, v in case["gold_criteria"].items() if pred.get(k) != v]
    if wrong:
        k = wrong[0]
        g, p = case["gold_criteria"][k], pred.get(k)
        if p is None:
            return "criterion_dropped"
        if g == "missing":
            return "hallucinated_evidence"          # claimed met/not_met for undocumented item
        if p == "missing":
            return "extraction_miss"                # evidence present but not found
        return "threshold_or_logic_error"
    if review.get("decision") != case["gold_decision"]:
        return "decision_rule_error"
    if "chunks" in out and citation_problems(out):
        return "citation_error"
    if out.get("verdict") and not out["verdict"]["passed"]:
        return "judge_loop_exhausted"
    return None


def score(case, out):
    review = out.get("review") or {}
    pred = {f["criterion"]: f["status"] for f in review.get("findings", [])}
    crit_ok = [pred.get(k) == v for k, v in case["gold_criteria"].items()]
    decision_ok = review.get("decision") == case["gold_decision"]
    grounded = ("chunks" not in out) or not citation_problems(out)
    return {"decision_ok": decision_ok, "criteria_acc": float(np.mean(crit_ok)),
            "task_success": decision_ok and all(crit_ok) and grounded, "grounded": grounded,
            "failure": tag_failure(case, out), "loops": out.get("loops", 0),
            "latency_s": out.get("latency_s"), "timings": out.get("timings", {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    cases = [json.loads(l) for l in config.CASES_PATH.read_text().splitlines()][: a.limit]
    REPORTS.mkdir(exist_ok=True)
    res = defaultdict(dict)
    with open(REPORTS / "results.jsonl", "w") as fh:
        for v in a.variants:
            for c in cases:
                req = {k: c[k] for k in ("case_id", "note", "order")}
                try:
                    out = run(req, v)
                    s = score(c, out)
                except Exception as e:  # count crashes as failures
                    s = {"decision_ok": False, "criteria_acc": 0.0, "task_success": False, "grounded": False,
                         "failure": f"crash:{type(e).__name__}", "loops": 0, "latency_s": None, "timings": {}}
                res[v][c["case_id"]] = s
                fh.write(json.dumps({"variant": v, "case_id": c["case_id"], "difficulty": c["difficulty"], **s}) + "\n")
                print(v, c["case_id"], "OK" if s["task_success"] else s["failure"])
    write_report(res, cases, a.variants)


def write_report(res, cases, variants):
    ids = [c["case_id"] for c in cases]
    L = ["# ClinAgent evaluation report", f"\nN = {len(ids)} synthetic PA requests\n",
         "| Variant | Task success (95% CI) | Decision acc | Criteria acc | Grounded | p50 / p95 latency (s) | Avg judge loops |",
         "|---|---|---|---|---|---|---|"]
    for v in variants:
        r = [res[v][i] for i in ids]
        ts = [x["task_success"] for x in r]
        lo, hi = bootstrap_ci(ts)
        lat = [x["latency_s"] for x in r if x["latency_s"] is not None] or [float("nan")]
        L.append(f"| {v} | {np.mean(ts):.0%} ({lo:.0%}-{hi:.0%}) | {np.mean([x['decision_ok'] for x in r]):.0%} | "
                 f"{np.mean([x['criteria_acc'] for x in r]):.0%} | {np.mean([x['grounded'] for x in r]):.0%} | "
                 f"{np.percentile(lat, 50):.1f} / {np.percentile(lat, 95):.1f} | {np.mean([x['loops'] for x in r]):.2f} |")
    if "full" in variants:
        L += ["\n## Paired significance vs full (exact McNemar)\n", "| Baseline | full-only wins | baseline-only wins | p |", "|---|---|---|---|"]
        full = [res["full"][i]["task_success"] for i in ids]
        for v in variants:
            if v != "full":
                m = mcnemar_exact(full, [res[v][i]["task_success"] for i in ids])
                L.append(f"| {v} | {m['a_only']} | {m['b_only']} | {m['p_value']:.3f} |")
    L.append("\n## Failure taxonomy (first-fault attribution)\n")
    for v in variants:
        cnt = Counter(res[v][i]["failure"] for i in ids if res[v][i]["failure"])
        L.append(f"- **{v}**: " + (", ".join(f"{k} ({n})" for k, n in cnt.most_common()) or "none"))
    L.append("\n## Task success by difficulty\n")
    diff = sorted({c["difficulty"] for c in cases})
    L += ["| Variant | " + " | ".join(diff) + " |", "|---" * (len(diff) + 1) + "|"]
    for v in variants:
        cells = [f"{np.mean([res[v][c['case_id']]['task_success'] for c in cases if c['difficulty'] == d]):.0%}" for d in diff]
        L.append(f"| {v} | " + " | ".join(cells) + " |")
    (REPORTS / "eval_report.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
