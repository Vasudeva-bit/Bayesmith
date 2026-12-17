# Problem

Configure sktime's seasonal mean forecaster for monthly passenger demand.
Compare seasonal periods and trailing windows against a nonseasonal 36-month
average. Use expanding training sets ending in 1956, 1957 and 1958, each
followed by a 12-month forecast. Reserve 1960 for a single final comparison.

```yaml
problem: Monthly airline forecasts with sktime NaiveForecaster
parameters:
  - {name: sp, type: categorical, choices: [1, 3, 6, 12], baseline: 1}
  - {name: window_length, type: stepped_integer, bounds: [12, 60], step: 6, baseline: 36}
pre_eval_constraints:
  - {name: complete_cycles, expression: "window_length % sp == 0", rationale: Use complete seasonal cycles.}
objectives: [{name: validation_MAE, direction: minimize}]
aggregation: mean over three 12-month validation folds
landscape: mixed_combinatorial
budget_trials: 12
validity_oracle: Require a finite forecast aligned with every validation timestamp.
environment_scope: ["sktime 0.40.1, bundled airline series, single-threaded native math"]
```

The search optimizes forecast error. It makes no inference about CPU speed.
