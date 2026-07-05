# Releasing agent-rewind

One-time setup, then a repeatable checklist. Everything is free.

## 1. GitHub (one-time)

```bash
cd rewind
rm -f src/rewind/__init__.py.new        # leftover scratch file
git init && git add -A && git commit -m "agent-rewind v0.4.0"
gh repo create rewind --public --source=. --push
# (or create the repo on github.com and: git remote add origin ... && git push -u origin main)
```

CI runs automatically on push (.github/workflows/ci.yml, py3.10-3.13).
Add the badge to README.md once the first run is green:

    ![ci](https://github.com/<you>/rewind/actions/workflows/ci.yml/badge.svg)

## 2. PyPI (one-time)

- Create an account at pypi.org.
- Recommended: Trusted Publishing (no API tokens). On PyPI: Add a new
  pending publisher -> GitHub -> repo `<you>/rewind`, workflow
  `release.yml`, environment `pypi`. Then a tag push publishes from CI.
- Manual alternative:

```bash
pip install build twine
python -m build                 # dist/*.whl + dist/*.tar.gz
twine check dist/*
twine upload dist/*             # prompts for PyPI credentials
```

## 3. Per-release checklist

1. `pytest` green, `ruff check src tests` clean.
2. Update CHANGELOG.md; move "(unreleased)" to the version+date.
3. Bump `version` in pyproject.toml AND `__version__` in
   src/rewind/__init__.py (keep them equal).
4. Commit, tag: `git tag v0.4.0 && git push --tags`.
5. Build + upload (or let the tag-triggered workflow publish).
6. Verify: `pip install agent-rewind` in a fresh venv;
   `rewind --help`; `pytest -p rewind.pytest_plugin --help | grep rewind`.

## Name note

PyPI package name is `agent-rewind` (import name `rewind`). Before first
upload confirm the name is still free: https://pypi.org/project/agent-rewind/
