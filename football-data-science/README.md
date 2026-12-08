# football-data-science

Data science portfolio projects using football as the case study ("AI & Sports").

## Project 1: Manchester United relegation odds (Premier League 2026-27)
Monte Carlo simulation (10,000 runs) of the rest of the season using a shrunk Poisson attack/defence model with parameter uncertainty propagated.

**Result (data through matchday 14, 6 Dec 2026):** United are 19th with 11 points. The probability of finishing in the bottom three is about 50% (47-50% across different shrinkage strengths). The median safety line is about 38 points.

> A probability analysis, not a certain prediction and not betting advice.

## Structure
```
data/       results_r1_14.csv, fixtures_remaining_r15_38.csv
src/        relegation_model.py  (fit, simulate, summarise)
notebooks/  01_relegation_simulation.ipynb  (full analysis, already executed)
figures/    charts for content
```

## How to run
```
pip install numpy pandas scipy matplotlib jupyter
jupyter nbconvert --to notebook --execute --inplace notebooks/01_relegation_simulation.ipynb
```

## Data
Results and fixtures come from fixturedownload.com (EPL 2026 feed) and were validated against the league table (points, goal difference, games played). The last four matchday-38 fixtures could not be read from the source and were inferred uniquely from the home/away rule (each pair meets once at each ground); this does not materially affect the conclusions.

## Limitations
Only 14 games per team, constant ratings over the season, no injuries/transfers/xG/last-season priors, independent Poisson goals, small backtest (40 matches). See section 5 of the notebook.
