# Technical report

Peibo Chai. *Reinforcement Learning for Cube Reorientation and Continuous Rotation with a Simulated Dexterous Hand*. December 2026.

[Read the report (PDF)](technical_report.pdf) · [LaTeX source](technical_report.tex) · [BibTeX references](references.bib)

## Build the PDF

The source uses the standard 11 pt LaTeX article class and the two vector PDFs in this directory. With pdfLaTeX and BibTeX installed, run the following from the repository root.

```sh
cd paper
mkdir -p build
pdflatex -halt-on-error -output-directory=build technical_report.tex
bibtex build/technical_report
pdflatex -halt-on-error -output-directory=build technical_report.tex
pdflatex -halt-on-error -output-directory=build technical_report.tex
```

The compiled report is written to `paper/build/technical_report.pdf`.

## Figures and data

| Figure | Vector PDF | Experimental records |
| --- | --- | --- |
| 1. World-X holding | [Learning to hold](figures/learning-to-hold.pdf) | [Recorded orientation errors](../evidence/replay_examples/x.npz) and [paired confirmation trials](../evidence/x_confirmation.csv) |
| 2. Outward-slip experiments | [Outward slip](figures/outward-slip.pdf) | [Drop-cost ablation](../evidence/z_drop_cost.csv), [paired displacements before loss](../evidence/z_late_loss_pairs.csv) and [retained full turns by seed](../evidence/z_fresh_endpoints.csv) |

To regenerate the figures from the released records, run `python3 scripts/visuals/figures.py --article` from the repository root with NumPy, Matplotlib, pdfLaTeX and PGF installed. The [scoring notes](../evidence/README.md#scoring-the-fresh-z-trials) describe the retrospective full-turn analysis.

The [Word document](technical_report.docx) is an earlier draft. The PDF above was compiled from the LaTeX source.
