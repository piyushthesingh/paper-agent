"""Runs the question set and reports citation pass rate, judge grounding and latency."""
import json, pathlib, statistics, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from agent import build_graph, claude

graph, rows = build_graph(), []
for q in json.loads((pathlib.Path(__file__).parent / "questions.json").read_text()):
    start = time.time()
    try:
        out = graph.invoke({"question": q})
        papers = "\n".join(f"[{p['id']}] {p['title']}\n{p['abstract']}" for p in out["papers"])
        verdict = claude(
            "Reply PASS if every claim in the answer is supported by the papers, or it rightly says "
            "they do not answer. Otherwise reply FAIL. Put PASS or FAIL first, then one sentence with the reason.",
            f"Question: {q}\nPapers:\n{papers}\nAnswer:\n{out['answer']}")
        rows.append({"q": q, "citations_ok": not out["problems"], "grounded": verdict.strip().startswith("PASS"),
                     "seconds": round(time.time() - start, 1), "judge": verdict.strip(), "answer": out["answer"]})
    except Exception as e:
        rows.append({"q": q, "error": str(e)})
    print(q, {k: v for k, v in rows[-1].items() if k not in ("q", "answer", "judge")})
    time.sleep(3)

done = [r for r in rows if "error" not in r]
print(f"\nCompleted {len(done)}/{len(rows)}")
if done:
    print(f"Citation checks passed: {sum(r['citations_ok'] for r in done)}/{len(done)}")
    print(f"Judged grounded: {sum(r['grounded'] for r in done)}/{len(done)}")
    print(f"Median latency: {statistics.median(r['seconds'] for r in done)}s")
(pathlib.Path(__file__).parent / "results.json").write_text(json.dumps(rows, indent=1))
