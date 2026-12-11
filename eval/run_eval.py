"""Ablation over all variants on data/cases.jsonl -> reports/results.jsonl + reports/eval_report.md

Usage: python -m eval.run_eval [--variants full single_rag ...] [--limit N] [--repeats R]

LLM outputs are not deterministic (some providers ignore temperature), so use --repeats 3
to report mean +/- std of task success and list cases whose outcome flips between runs.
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
    return "unknown"


def score(case, out):
    review = out.get("review") or {}
    pred = {f["criterion"]: f["status"] for f in review.get("findings", [])}
    crit_ok = [pred.get(k) == v for k, v in case["gold_criteria"].items()]
    decision_ok = review.get("decision") == case["gold_decision"]
    grounded = ("chunks" not in out) or not citation_problems(out)
    success = decision_ok and all(crit_ok) and grounded
    verdict = out.get("verdict") or {}
    return {"decision_ok": decision_ok, "criteria_acc": float(np.mean(crit_ok)),
            "task_success": success, "grounded": grounded,
            "failure": None if success else tag_failure(case, out),
            "judge_unresolved": bool(verdict) and not verdict.get("passed", True),
            "loops": out.get("loops", 0), "latency_s": out.get("latency_s"), "timings": out.get("timings", {}),
            # predictions, so failures can be inspected without re-running
            "gold_decision": case["gold_decision"], "pred_decision": review.get("decision"),
            "gold_criteria": case["gold_criteria"], "pred_criteria": pred,
            "rationale": review.get("rationale"), "judge_issues": verdict.get("issues", []),
            "citations": {f["criterion"]: f["citation_ids"] for f in review.get("findings", [])}}


def crash(e):
    return {"decision_ok": False, "criteria_acc": 0.0, "task_success": False, "grounded": False,
            "failure": f"crash:{type(e).__name__}", "judge_unresolved": False, "loops": 0,
            "latency_s": None, "timings": {}, "error": str(e)[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--repeats", type=int, default=1)
    a = ap.parse_args()
    cases = [json.loads(l) for l in config.CASES_PATH.read_text().splitlines()][: a.limit]
    REPORTS.mkdir(exist_ok=True)
    res = defaultdict(lambda: defaultdict(list))  # variant -> case_id -> [score per repeat]
    with open(REPORTS / "results.jsonl", "w") as fh:
        for rep in range(a.repeats):
            for v in a.variants:
                for c in cases:
                    req = {k: c[k] for k in ("case_id", "note", "order")}
                    try:
                        s = score(c, run(req, v))
                    except Exception as e:  # count crashes as failures
                        s = crash(e)
                    res[v][c["case_id"]].append(s)
                    fh.write(json.dumps({"variant": v, "repeat": rep, "case_id": c["case_id"],
                                         "service": c["service"], "difficulty": c["difficulty"], **s}) + "\n")
                    fh.flush()
                    print(f"[{rep + 1}/{a.repeats}] {v} {c['case_id']}", "OK" if s["task_success"] else s["failure"])
    write_report(res, cases, a.variants, a.repeats)


def write_report(res, cases, variants, repeats):
    ids = [c["case_id"] for c in cases]

    def rate(v, key, rep):
        return float(np.mean([res[v][i][rep][key] for i in ids]))

    def majority(v):  # per-case success across repeats (>= half the runs)
        return [np.mean([s["task_success"] for s in res[v][i]]) >= 0.5 for i in ids]

    L = ["# ClinAgent evaluation report", f"\nN = {len(ids)} synthetic PA requests x {repeats} repeat(s)\n",
         "| Variant | Task success mean ± std | Majority-vote success (95% CI) | Decision acc | Criteria acc "
         "| Grounded | p50 / p95 latency (s) | Avg reviewer passes |",
         "|---|---|---|---|---|---|---|---|"]
    for v in variants:
        per_rep = [rate(v, "task_success", r) for r in range(repeats)]
        maj = majority(v)
        lo, hi = bootstrap_ci(maj)
        allruns = [s for i in ids for s in res[v][i]]
        lat = [s["latency_s"] for s in allruns if s["latency_s"] is not None] or [float("nan")]
        L.append(f"| {v} | {np.mean(per_rep):.0%} ± {np.std(per_rep):.0%} | {np.mean(maj):.0%} ({lo:.0%}-{hi:.0%}) | "
                 f"{np.mean([s['decision_ok'] for s in allruns]):.0%} | {np.mean([s['criteria_acc'] for s in allruns]):.0%} | "
                 f"{np.mean([s['grounded'] for s in allruns]):.0%} | "
                 f"{np.percentile(lat, 50):.1f} / {np.percentile(lat, 95):.1f} | "
                 f"{np.mean([s['loops'] for s in allruns]):.2f} |")

    if "full" in variants and len(variants) > 1:
        L += ["\n## Paired significance vs full (exact McNemar, majority-vote per case)\n",
              "| Baseline | full-only wins | baseline-only wins | p |", "|---|---|---|---|"]
        full = majority("full")
        for v in variants:
            if v != "full":
                m = mcnemar_exact(full, majority(v))
                L.append(f"| {v} | {m['a_only']} | {m['b_only']} | {m['p_value']:.3f} |")

    L.append("\n## Failure taxonomy (first-fault attribution, failed runs only)\n")
    for v in variants:
        cnt = Counter(s["failure"] for i in ids for s in res[v][i] if s["failure"])
        unresolved = sum(s["judge_unresolved"] and s["task_success"] for i in ids for s in res[v][i])
        L.append(f"- **{v}**: " + (", ".join(f"{k} ({n})" for k, n in cnt.most_common()) or "none")
                 + (f" · passed despite unresolved Judge issues: {unresolved}" if unresolved else ""))

    if repeats > 1:
        L.append("\n## Unstable cases (outcome flips across repeats)\n")
        for v in variants:
            flips = [i for i in ids if len({s["task_success"] for s in res[v][i]}) > 1]
            L.append(f"- **{v}**: {len(flips)}/{len(ids)}" + (f" ({', '.join(flips)})" if flips else ""))

    for title, key in [("difficulty", "difficulty"), ("service", "service")]:
        groups = sorted({c[key] for c in cases})
        L += [f"\n## Task success by {title} (all runs)\n",
              "| Variant | " + " | ".join(groups) + " |", "|---" * (len(groups) + 1) + "|"]
        for v in variants:
            cells = [f"{np.mean([s['task_success'] for c in cases if c[key] == g for s in res[v][c['case_id']]]):.0%}"
                     for g in groups]
            L.append(f"| {v} | " + " | ".join(cells) + " |")

    (REPORTS / "eval_report.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
