# Data

The dataset is **not included** in this repository (the project guidelines ask us not to redistribute data), so download it yourself using one of the options below.

## Dataset
**Energy Efficiency (ENB2012)** - UCI Machine Learning Repository, dataset id 242
- Page: <https://archive.ics.uci.edu/dataset/242/energy+efficiency>
- Creators: Angeliki Xifara and Athanasios Tsanas
- Citation: A. Tsanas, A. Xifara, *Accurate quantitative estimation of energy performance of residential buildings using statistical machine learning tools*, Energy and Buildings 49 (2012) 560-567.
- Licence: stated on the UCI page (listed as CC BY 4.0 at the time of writing; please confirm there).
- How it was generated: computer simulation of 12 building shapes combined with different orientations, glazing areas and glazing distributions - not measured data.

Record the following for your report: download URL, access date (`[YYYY-MM-DD]`), file name `ENB2012_data.xlsx`, 768 rows, 10 columns.

## Files expected
| File | Where to put it |
|---|---|
| `ENB2012_data.xlsx` | in `data/` (git-ignored), and/or next to the notebook you run (see below) |

## How to get it
**Option A - manual download.** Open the UCI page, click *Download*, unzip, and copy `ENB2012_data.xlsx` into this folder.

**Option B - Python (`ucimlrepo`).**
```python
# pip install ucimlrepo openpyxl
from ucimlrepo import fetch_ucirepo
ds = fetch_ucirepo(id=242)
df = pd.concat([ds.data.features, ds.data.targets], axis=1)
df.to_excel("data/ENB2012_data.xlsx", index=False)
```

## Columns
| Code | Name used in our notebooks/app | Description | Values |
|---|---|---|---|
| X1 | Relative_Compactness | volume-to-surface ratio | 12 distinct values (0.62-0.98) |
| X2 | Surface_Area | total exterior surface area | 514.5-808.5 |
| X3 | Wall_Area | wall area | 245-416.5 |
| X4 | Roof_Area | roof area | 110.25-220.5 |
| X5 | Overall_Height | building height | 3.5 or 7 |
| X6 | Orientation | orientation code | 2, 3, 4, 5 |
| X7 | Glazing_Area | glazing as a fraction of floor area | 0, 0.10, 0.25, 0.40 |
| X8 | Glazing_Dist | glazing distribution code (0 = no glazing) | 0-5 |
| Y1 | Heating_Load | target 1 | 6.01-43.10 |
| Y2 | Cooling_Load | target 2 | 10.90-48.03 |

Some notebooks use the raw names `X1`-`X8`, `Y1`, `Y2`; others use the readable names (the heating/cooling boosting notebooks call X8 `Glazing_Distribution`). They refer to the same columns.

## Where each notebook looks for the file
| Folder | Expected path |
|---|---|
| `notebooks/linear_regularized` | uploaded when prompted in Colab (`files.upload()`) |
| `notebooks/polynomial_svr_knn` | `data/ENB2012_data.xlsx` inside that folder |
| `notebooks/trees_bagging` | fetched with `ucimlrepo`, or `ENB2012_data.xlsx` next to the notebook |
| `notebooks/gradient_boosting` | `ENB2012_data.xlsx` next to the notebooks |

## Quick verification
```python
import pandas as pd
df = pd.read_excel("data/ENB2012_data.xlsx")
assert df.shape == (768, 10) and df.isna().sum().sum() == 0
print(df.iloc[:, -2:].mean().round(2).tolist())   # expected [22.31, 24.59]
```

## Do not commit the data
`.gitignore` excludes `data/*.xlsx` and `data/*.csv`. Check `git status` before committing.
