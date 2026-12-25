.PHONY: eval

# Run all the evaluations and add a row to benchmarks/results.md
eval:
	uv run --env-file .env python benchmarks/evaluate.py
