# Contributing

Thank you for helping. Bug reports, results that came out badly, ideas and pull requests are all welcome.

## Reporting a bad result

Open an issue with the "Bad result" template. The most useful things to include:

- the photograph, if you are allowed to share it (or a description of it)
- the exact command you ran
- `report.txt` and `comparison.png` from the output folder

## Development setup

```text
git clone https://github.com/bulentbucaklar/photo-to-relief
cd photo-to-relief
python -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"        # Windows: .venv\Scripts\python
.venv/bin/python -m pytest                          # fast tests, no model download
.venv/bin/python -m pytest -m slow                  # large-data tests
.venv/bin/python -m ruff check .
```

The tests use synthetic photographs and a stand-in for the depth model, so they run without a GPU,
without PyTorch and without downloading anything.

## Ground rules for code

- Millimetres everywhere; the geometry conventions are pinned by the tests.
- AI stays upstream of the height map. The geometry, mesh, CNC and export code never imports an AI
  framework (a test enforces this), and nothing imports PyTorch at module level.
- Every new behaviour comes with a test. Measure before you claim a figure.
- No placeholder functions.
- Never call an STL "manufacturable" on the strength of watertightness alone: report what was checked.

## Licence of contributions

By submitting a pull request you agree that your contribution is licensed under the
GPL-3.0-or-later, the licence of this project. There is no contributor licence agreement.
