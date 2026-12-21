# Paper agent

A small LangGraph agent that answers a research question from arXiv abstracts, with citations.

Flow: plan searches, retrieve papers, write the answer, check the citations, retry once if a check fails.

## Run

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    export ANTHROPIC_API_KEY=your-key
    python agent.py "How are LLM agents evaluated?"

## Test and evaluate

    python -m unittest discover tests
    python evals/run.py

The evals report completion, citation checks, an LLM judge's grounding verdict and median latency.

## Latest run (21 Dec 2026)

10 questions: 10/10 passed the citation check, 9/10 judged grounded by an LLM, median latency 19.6s.
Earlier runs scored lower until bugs in the reply limit, the citation check and the judge's input were fixed.

## Limits

Reads abstracts only, not full papers. The citation check confirms that a cited paper was retrieved,
not that it supports the claim; the judge covers that and can be wrong. Built with help from Claude.
