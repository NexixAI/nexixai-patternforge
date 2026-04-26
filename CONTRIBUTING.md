# Contributing to patternforge

Thanks for your interest. This is academic research code; contributions should align with the research goals (target-aware compilation of N-dimensional access patterns).

## Quick fixes

Typos, doc clarifications, small bug fixes:

1. Fork the repo
2. Make your change on a branch
3. Open a pull request
4. Reference the section of the paper or code your change touches

## Research-relevant contributions

Larger contributions that affect the modeler, codegen, or experimental validation:

1. **Open an issue first** describing the change, the motivation, and what experimental evidence (if any) supports it
2. **Wait for sign-off** before implementation. Research code lives or dies by methodology rigor; let's discuss before you build
3. **Submit a PR** with the implementation + any new tests + benchmark results if applicable

Pre-commit interpretation discipline: if your change affects benchmark results, write down your prediction BEFORE running the experiment. The `experiments/pre-commit-interpretation.md` and `experiments/pre-commit-4d-validation.md` files document this practice.

## Tests

```
PYTHONPATH=. python3 -m pytest tests/ -x --tb=short
```

47 unit tests must continue passing. New functionality should add tests.

## Code of conduct

Be technical, be specific, be respectful. Disagreements about methodology are welcome; ad hominem is not.

## License

By contributing, you agree that your contributions will be licensed under the MIT License (see `LICENSE`).
