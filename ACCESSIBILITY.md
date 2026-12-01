# Accessibility

This file describes what the project does so that its figures, tables and documents can be
read by as many people as possible, and where it still falls short. It makes no claim of
conformance with a formal standard.

## What is in place

- **Colour.** Figures draw from the colour-blind-safe palette of Okabe and Ito (2008),
  defined in `autofed.style`. The palette's yellow, which is hard to see on white, is left
  out of the automatic colour cycle.
- **Stable colours.** A recurring series keeps its colour in every figure: the actual path
  is black, each benchmark rule and each economy has a fixed colour.
- **More than colour.** When a figure carries more lines than the palette has colours, the
  additional lines are told apart by dash pattern as well.
- **Tables as data.** Every table exhibit is saved as an image and as a `.csv` (or `.txt`)
  file of the same name, so its numbers can be read by a screen reader or a script.
- **Text for every exhibit.** Each notebook writes a `manifest.json` that gives the label,
  title and explanatory note of every figure and table it produces.
- **The run monitor.** `scripts/watch_exhibits.py` shows tables as real HTML tables, follows
  the system's light or dark setting, and states the status of a run in words.

## Known gaps

- Figures embedded in the notebooks and in the exported PDFs have no alternative text. The
  title and note in `manifest.json` are the nearest substitute.
- The exported PDFs are not tagged and have not been tested with a screen reader.
- Table images in the notebooks are pictures of text; the `.csv` beside each one is the
  accessible form.
- The run monitor marks the state of each notebook with a coloured dot only, and it has not
  been tested with a screen reader or with keyboard-only use.
- The mathematical notation in notebooks is LaTeX rendered by the notebook viewer, and its
  accessibility depends on that viewer.

## Asking for another format

If you cannot use a figure, table or document in the form it is published, write to the
maintainers and say which exhibit you need and in what form:

- Nikhil Sunder, <nss106@miami.edu>
- Erotokritos Skordilis, <eskordilis@bus.miami.edu>

The underlying numbers of every exhibit can be regenerated from the notebooks, so a table of
values behind any figure can be provided.
