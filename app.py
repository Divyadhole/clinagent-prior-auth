"""Gradio demo (Hugging Face Spaces entrypoint)."""
import json

import gradio as gr

from clinagent import config
from clinagent.graph import run

try:  # Hugging Face ZeroGPU expects at least one @spaces.GPU function; the app itself runs on CPU
    import spaces

    @spaces.GPU
    def _zerogpu_placeholder():
        return True
except ImportError:
    pass

CASES = ([json.loads(l) for l in config.CASES_PATH.read_text().splitlines()]
         if config.CASES_PATH.exists() else [])
ICON = {"met": "✅", "not_met": "❌", "missing": "⚠️"}


def load_case(cid):
    c = next((c for c in CASES if c["case_id"] == cid), None)
    return (c["order"], c["note"]) if c else ("", "")


def review(order, note):
    out = run({"case_id": "demo", "order": order, "note": note}, "full")
    r = out["review"]
    chunks = {c["id"]: c for c in out.get("chunks", [])}
    md = [f"## Recommendation: **{r['decision'].upper()}**", r["rationale"], "", "### Criteria"]
    for f in r["findings"]:
        md.append(f"{ICON[f['status']]} **{f['criterion']}** ({f['status']})  \n> {f['evidence'] or '_not documented_'}")
        for cid in f["citation_ids"]:
            if c := chunks.get(cid):
                md.append(f"<details><summary>📄 {c['policy_id']} · {c.get('section') or cid}</summary>\n\n{c['text']}\n</details>")
    v = out.get("verdict", {})
    trace = ["### Agent trace", f"- Judge: {'passed' if v.get('passed') else 'issues: ' + '; '.join(v.get('issues', []))}",
             f"- Reviewer passes: {out.get('loops')}", f"- Total latency: {out['latency_s']:.1f}s"]
    trace += [f"- {k}: {s:.2f}s" for k, s in out.get("timings", {}).items()]
    return "\n\n".join(md), "\n".join(trace)


with gr.Blocks(title="ClinAgent") as demo:
    gr.Markdown("# ClinAgent: multi-agent prior authorization review\n"
                "Planner → Retriever → Clinical Reasoner → Policy Reviewer ⇄ Judge. "
                "**Synthetic data only. Decision support, not a coverage determination.**")
    with gr.Row():
        with gr.Column():
            first = CASES[0] if CASES else {"case_id": None, "order": "", "note": ""}
            pick = gr.Dropdown([c["case_id"] for c in CASES], value=first["case_id"], label="Sample case")
            order = gr.Textbox(label="Order", value=first["order"])
            note = gr.Textbox(label="Clinical note", lines=10, value=first["note"])
            btn = gr.Button("Review", variant="primary")
        with gr.Column(scale=2):
            result = gr.Markdown()
        with gr.Column(scale=1):
            trace = gr.Markdown()
    pick.change(load_case, pick, [order, note])
    btn.click(review, [order, note], [result, trace])

if __name__ == "__main__":
    demo.launch()
