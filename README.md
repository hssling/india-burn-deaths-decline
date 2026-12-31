# Burn deaths among women in India, 2016-2024: police records and death certificates

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25840868.svg)](https://doi.org/10.5281/zenodo.25840868)

Version 1.0.0: https://doi.org/10.5281/zenodo.25840869

Data and code for the manuscript "Is the fall in burn deaths among Indian women real? Police records and death certificates by age, 2016-2024" (H S Siddalingaiah), under review. The study asks whether the steep fall in recorded burn deaths is real or reflects poorer recording.

## Data (`data/`)
| File | Content |
|---|---|
| `police_long.csv` | Police-recorded deaths by state, sex, cause and year. `a_` = accidental, `s_` = suicide |
| `police_age.csv` | Police-recorded accidental deaths by age and sex, all India |
| `mccd_long.csv`, `mccd_2016.csv` to `mccd_2024.csv` | Medically certified deaths by state, sex, cause and year |
| `mccd_age_burns.csv`, `mccd_age_nonburn.csv` | Certified deaths from burns and from other injuries, by age |
| `age_change.csv` | Death rates by age, 2016 and 2024, and the change |
| `analysis_panel.csv` | Burn deaths from both sources, joined |
| `extra_2014_2015/` | Certified burn deaths for 2014 and 2015 |

States are two-letter codes. `NS` = age not stated. Sources: *Accidental Deaths & Suicides in India* (National Crime Records Bureau) and *Report on Medical Certification of Cause of Death* (Registrar General of India). All figures are published aggregates and no person can be identified. The source PDFs are not redistributed.

**Read before use**
- Both sources miss many burn deaths. Use them for change over time, not for the true number of deaths.
- States must not be ranked from these counts. The two sources agree poorly between states.
- Some states reported zero certified burn deaths in years when deaths had clearly occurred (Assam, Jharkhand, Maharashtra, Uttar Pradesh and West Bengal).
- Haryana, Jammu and Kashmir and Uttar Pradesh have no certificate columns in one or both of 2014 and 2015.
- The model cannot detect a loss of recording shared by both systems. See scenario E of the simulation tests.

## Reproduce
Run every script from the top folder.
```
pip install -r requirements.txt
python src/04_tests.py           # first tests of the two sources
python src/07_relabel_bound.py   # could deaths have moved to other categories?
python src/10_score.py           # score of the simulation tests
python src/14_long.py            # other starting years and definitions
python paper/figs.py             # figures 1 and 2
python verify.py                 # recomputes the reported results with separate code
```
Model results are included, so the model need not be refitted. To refit, install `requirements-model.txt` and run `src/11_fit_real.py` (main fits), `src/12_checks.py` and `src/17_posthoc.py` (further analyses), or `src/09_simulate.py` (simulation tests, slow).

Scripts 01, 01b, 02, 03, 13, 15, 16 and 18 record how the tables were read from the source PDFs. They need those files, and 02 also needs a police table from a wider project, so they will not run on their own.

`docs/model_plan.md` is the analysis plan. It was written before the model was run, was not registered, and marks every later change. `docs/reported_results.json` holds the statements that `verify.py` checks.

## Use of AI
Claude (Anthropic) helped to write and check the code and to draw the figures. The author is responsible for the content.

## Licence
Code: MIT. Compiled data and results: CC BY 4.0. See `LICENSE`.
