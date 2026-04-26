# Security Policy

This is a research project. The code is intended for academic experimentation, benchmarking, and reproducibility, not production deployment.

## Reporting

If you discover a security-relevant issue (e.g., a code generation bug that produces unsafe kernel output, or a benchmark methodology issue that affects reproducibility), please use GitHub's private security advisory feature:

1. Go to the repository's "Security" tab
2. Click "Report a vulnerability"
3. Fill in the details

Do NOT open a public issue for a security vulnerability.

## Scope

Things that count as security-relevant for this project:

- Code generation outputs that would corrupt memory or produce incorrect computation in a downstream user's program
- Benchmark scripts with measurement bugs that produce systematically biased results

Things that do NOT count:

- Performance regressions
- Build issues on a specific platform
- Disagreements with the research methodology (those belong in regular issues / PRs)

## Response timeline

Acknowledgement within 5 business days. Disclosure timeline coordinated with the reporter.
