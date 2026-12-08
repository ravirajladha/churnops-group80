# Team tasks: one small addition per member

Each member adds one small feature on their own branch, with a test, and opens a pull request into `main`.
Nothing already in the project is changed or removed; every task is a new piece.

## Before you start (everyone)

```bash
git clone -b <your-branch> https://github.com/ravirajladha/churnops-group80.git
cd churnops-group80
git config user.name "<your full name>"
git config user.email "<the email on your GitHub account>"
```

Then follow `docs/TEAM-START.html` steps 1 to 6 (install, `fetch-data`, `run-once --local`), and check that
`pytest` shows 130 passed **before** you change anything.

When your task is done:

```bash
pytest                      # all tests green, including your new one
git add .
git commit -m "<one line saying what you added>"
git push
```

Then open a pull request from your branch into `main` on GitHub. The Actions CI runs all tests on it.

| Member | Branch | Part |
| --- | --- | --- |
| A Yamuna Shivani | `shivani/part-1` | 1. Data quality |
| Aditya Anand | `aditya/part-2` | 2. Model evaluation |
| Ankita Priya | `ankita/part-4` | 4. API |

---

## Task 1 (Shivani): a "no negative numbers" quality check

**Why:** a bill, a tenure or a total charge can never be below zero. If a broken export sends `-50`,
the pipeline should say so in the quality report instead of training on it.

**File:** `src/churnops/quality.py`

1. Read `_duplicate_ids` (near the bottom). Your function has the same shape.
2. Add a new function `_non_negative(df, cfg) -> Check`:
   - the columns to look at are `cfg.dataset.numeric`
   - for each column, count the values below 0 (`(df[column] < 0).sum()`); blanks do not count
   - return `Check("non_negative", "validity", True, "no negative values")` when every count is 0
   - otherwise return `passed=False` with a detail such as `"bill: 2 negative values"`
3. Add `_non_negative(df, cfg),` to the list inside `check_quality`.

**Test:** `tests/test_quality.py`. Read `test_unexpected_target_value_fails_validity` and copy its pattern:
- clean data (`tiny_df`) passes your check
- set one value negative (`df.loc[0, "bill"] = -5`) and the check fails and names `bill`

**Run:** `pytest tests/test_quality.py`, then `churnops run-once --local` and look for `non_negative` in the
new run's `quality.json`.

**Report and video:** one line in Part 1, "added a validity check that rejects negative numeric values",
with a screenshot of `quality.json` showing the check.

---

## Task 2 (Aditya): a confusion-matrix chart

**Why:** the model already counts its right and wrong guesses (`confusion_matrix` in `model.json`), but
there is no picture of it. A 2x2 chart shows at a glance how many leavers were caught and how many were missed.

**File:** `src/churnops/charts.py`

1. Read `importance_chart`. Your function has the same shape: data in, one matplotlib `Figure` out.
2. Add `confusion_matrix_chart(matrix: list[list[int]]) -> Figure`:
   - `matrix` is `[[TN, FP], [FN, TP]]`
   - draw it with `ax.imshow(matrix)` and write each number in its cell with `ax.text(...)`
   - label the axes "Predicted" (Stay / Leave) and "Actual" (Stay / Leave), with a title
   - if `matrix` is empty (training was skipped), return `_message("Confusion matrix", "model not trained in this run")`
3. Save it after training in **both** places a run happens:
   - `src/churnops/pipeline.py`, after `run.save_json("model", trained)`:
     `run.save_figure("confusion_matrix", confusion_matrix_chart(trained.confusion_matrix))`
   - `src/churnops/flow.py`, after `run.save_json("model", result)`: the same line with `result`

**Test:** `tests/test_charts.py`. Read `test_heatmap_and_importance` and copy its pattern:
- `confusion_matrix_chart([[50, 10], [5, 35]])` returns a `Figure`
- `confusion_matrix_chart([])` also returns a `Figure` (no crash)

**Run:** `pytest tests/test_charts.py`, then `churnops run-once --local` and open
`confusion_matrix.png` in the new run folder.

**Report and video:** the chart goes into Part 2 next to the metrics, with one line explaining TP / FN.

---

## Task 3 (Ankita): a `GET /model/metrics` endpoint

**Why:** `/predict` uses the newest model, but a caller cannot ask how good that model is.
This endpoint returns the newest model's scores.

**File:** `src/churnops/service.py`

1. Read `latest_run` (`GET /runs/latest`). Your endpoint has the same shape.
2. Add `@app.get("/model/metrics", response_model=dict, tags=["model"])`:
   - walk `runs_newest_first()` and find the first run folder that has `model.json`
   - read it (`json.loads(path.read_text(encoding="utf-8"))`) and skip it if `"skipped"` is true
   - return `{"run_id": ..., "algorithm": ..., "metrics": ..., "confusion_matrix": ...}`
   - if no run has a trained model, raise `HTTPException(status_code=404, detail="no trained model yet")`

**Test:** `tests/test_service.py`. Read `test_latest_is_404_before_any_run_and_200_after` and copy its pattern:
- before any run, `/model/metrics` answers 404
- after `run_local(svc_cfg)`, it answers 200 and `"accuracy"` is in `metrics`

**Postman:** add one request "GET model metrics" to `postman/churnops.postman_collection.json`
(copy the "Latest run" request and change the path).

**Run:** `pytest tests/test_service.py`, then `churnops api-serve` and open
`http://127.0.0.1:8000/docs`: the new endpoint shows under "model". Try it there and in Postman.

**Report and video:** the Swagger and Postman screenshots of the new endpoint go into Part 4.
