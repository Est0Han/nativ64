# Status card

`docs/status-pipeline.svg` is the pipeline card shown in the README. It is generated, never
edited by hand.

To update it after a corpus measure:

1. Edit the figures, `date` and `revision` in `docs/status.json`.
2. Regenerate: `python3 -I tools/status_card.py docs/status.json docs/status-pipeline.svg`
3. Commit both files. `python3 -I -m unittest discover -s tools -p 'test_*.py'` (also run by CI)
   fails if the SVG no longer matches the JSON.

A stage has a `title` and any of `status`, `bars` (`label`, `done`, `total`), `total` and `note`.
`--dark` forces the dark palette, to preview it with a renderer that ignores media queries.
