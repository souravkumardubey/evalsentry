# Benchmarks

## Planted regressions

[`planted_regressions.py`](planted_regressions.py) measures how well regression
detectors tell real regressions from LLM noise. It simulates an app with 50
tests per run, 70% reliable (pass 95-100% of the time) and 30% flaky (60-90%).
Each simulated pull request lowers the pass rate of 5 random tests by 30, 50
or 80 points; the other 45 are unchanged, so any flag on them is a false
alarm. Every method sees the same 1,000 simulated pull requests.

```bash
uv run --group bench python benchmarks/planted_regressions.py   # ~20 s, offline
```

Results: [`results/planted_regressions.md`](results/planted_regressions.md)
and [`results/planted_regressions.svg`](results/planted_regressions.svg).
The run is seeded, so the same code always produces the same files.
