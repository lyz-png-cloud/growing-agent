# Contributing to Growing Agent

Small reproductions are valuable. For example, can a forgotten statement still surface in a follow-up question after a database restart? An example that shows when a problem stops occurring is useful too.

## Reproduce a problem

1. Use a clean checkout on Windows with Python 3.14. Keep personal chats and credentials out of the working directory.
2. Follow the [test setup](README.md#run-the-offline-tests) and run `python -B -S demo.py`.
3. Replace all inputs with fictional ones. Use a temporary database and deterministic fake replies. Check both the original transcript and what would be eligible for the next model request.
4. Report the expected result, the observed result and the smallest commands that distinguish them. Use [private reporting](SECURITY.md) for sensitive issues.

## Propose a change

- Keep each pull request focused. Explain the failure or research question and the behavior after the change.
- Put regression tests in `tests/`. Exercise both a valid case and a case that must be rejected. Account for restarts, corrected evidence and incomplete replies where relevant.
- Run `python -B -m unittest discover -s tests -t . -v` in your prepared environment. List any skipped or untested cases and the OS you used. No API key or real chat is needed.
- Check the diff for private inputs, generated databases and provider output. Do not add live model calls to automated tests.
- Distinguish a change in stored records from a change in behavior. If reporting an evaluation, give the inputs, denominator, failure cases and limits of the evidence.

The project is distributed under the [MIT License](LICENSE). Submit only material you have permission to share under that license.
