# Data attribution

The contracts and labels in this folder are a subset of the **Contract Understanding
Atticus Dataset (CUAD) v1**, created by [The Atticus Project](https://www.atticusprojectai.org/cuad)
and licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

> Hendrycks, D., Burns, C., Chen, A., & Ball, S. (2021). *CUAD: An Expert-Annotated NLP Dataset
> for Legal Contract Review*. NeurIPS Datasets and Benchmarks.

Changes made: selection of 60 contracts of 8000-40000 characters, renamed with short
ids (see `manifest.csv`), and extraction of the answers of 13 label categories, and of the
clause spans of 12 of them, into `gold.jsonl`. The underlying contracts are public filings
from the SEC EDGAR system; the Atticus Project makes no representation about their licence status.
