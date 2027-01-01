# Judge calibration study

Can the LLM judge be trusted? This study measures how often evalsentry's
`llm_judge` (with `gpt-4o-mini`) agrees with a human on 150 support-bot replies.

**Status:** the tooling is ready; the study has not been run yet. It needs an
OpenAI API key (cost: a few cents) and about an hour of labelling.

## Running it

```bash
# 1. Generate 150 replies of mixed quality (25 questions x 6 replies)
OPENAI_API_KEY=sk-... uv run python benchmarks/judge_calibration/make_items.py

# 2. Label them by hand: p = satisfies the rubric, f = doesn't (resumable, q to stop)
uv run evalsentry label benchmarks/judge_calibration/items.jsonl \
  -o benchmarks/judge_calibration/labels.jsonl

# 3. Let the judge grade the same replies and compare
OPENAI_API_KEY=sk-... uv run evalsentry calibrate benchmarks/judge_calibration/labels.jsonl \
  --suite benchmarks/judge_calibration/judge.yaml --show 20 \
  --json-out benchmarks/judge_calibration/results.json
```

Commit `items.jsonl`, `labels.jsonl` and `results.json`, and add the headline
numbers (agreement, Cohen's κ with its interval, lenient vs strict mistakes)
to this file.

## Design notes

- Replies are generated with deliberately mixed quality (correct, subtly
  flawed, clearly bad) so agreement is measured on hard cases, not only easy
  ones. They are shuffled and unlabelled, so the labeller isn't primed.
- Label each reply against its rubric only, as the judge is asked to.
- Cohen's κ corrects for chance agreement; the split into *too lenient*
  (judge passes what you failed) and *too strict* shows which way the judge
  errs. The disagreement list is the most useful output: it shows which
  rubrics are ambiguous.
- Landis & Koch bands: κ > 0.8 almost perfect, 0.6-0.8 substantial,
  0.4-0.6 moderate.
