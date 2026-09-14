# Agent instructions

Read [README.md](README.md) and [docs/conventions.md](docs/conventions.md) before
changing the package.

- Keep Persistra focused on acquisition, causal preparation, signal diagnostics,
  and analysis of caller-supplied returns. Keep it independent of Trading Engine.
- Remove obsolete paths without compatibility aliases. Choose simple, modular
  implementations and established libraries. Check current dependency documentation
  and types before adding code.
- Interview before nontrivial work: ask about scope, API shape, edge cases, and tests,
  then confirm the approach before writing code. Do not request confirmation again
  for an already approved stage.
- Write short, active sentences in plain American English.
- Run `make check` for completed changes and before committing. Add focused tests
  for meaningful behavior; keep ordinary tests offline.
- Follow the README's branch and commit workflow. Do not add AI attribution to
  commits, pull requests, code comments, or documentation.
- The owner controls pushes, merges, version changes, tags, and publication. Each
  requires explicit direction; implementation work does not authorize them.
