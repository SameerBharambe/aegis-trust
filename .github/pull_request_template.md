## Summary
- Briefly describe the architectural change, benchmark update, or bugfix.

## Verification Checklist
- [ ] uv run ruff check src tests benchmarks
- [ ] uv run ruff format --check src tests benchmarks
- [ ] uv run bandit -r src/ -ll
- [ ] uv run pytest -v
"@;
 = @"
version: 2
updates:
  - package-ecosystem: pip
    directory: /
    schedule:
      interval: weekly
  - package-ecosystem: github-actions
    directory: /
    schedule:
      interval: weekly
