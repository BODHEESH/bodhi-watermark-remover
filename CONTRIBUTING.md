# Contributing

Thank you for helping. Bug reports, documentation fixes and code are all welcome.

## Set up

You need Python 3.10 or newer, and FFmpeg on your `PATH`.

```bash
git clone https://github.com/BODHEESH/bodhi-watermark-remover.git
cd bodhi-watermark-remover
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
make install                # or: pip install -e ".[dev]"
pre-commit install
```

## Before you open a pull request

```bash
make format   # black, and ruff with automatic fixes
make lint     # the same checks as CI
make test
```

- Open an issue first for anything large, so that we can agree on the approach.
- Add a test for each bug fix or feature. The tests create their own small videos, so do not commit media files.
- Describe changes that users will notice in `CHANGELOG.md`, under "Unreleased".
- Keep heavy dependencies optional, and import them only where they are used.

A new inpainting engine only has to implement one method. See
[Adding an engine](docs/how-it-works.md#adding-an-engine).

## Releases

Maintainers change `src/bodhi_unwatermark/version.py`, move the "Unreleased" notes in
`CHANGELOG.md` under the new version, and push a tag such as `v0.2.0`. The release workflow
tests and builds the package and creates the GitHub release. It also publishes to PyPI if the
repository variable `PUBLISH_TO_PYPI` is `true` and PyPI
[trusted publishing](https://docs.pypi.org/trusted-publishers/) is set up.

By taking part you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).
