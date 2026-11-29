# Business understanding (assignment step 1.1)

## The problem

A telecom operator loses customers every month. Winning a new customer costs several times more
than keeping an existing one, so the retention team wants to know, **before** a customer leaves:

1. **Who** is likely to churn (leave) in the near future?
2. **Why**: which contract, service and billing factors go together with churn?

This is a **binary classification** problem: for each customer, predict `Churn = Yes / No`, and
explain which features drive it.

## Who uses the answer, and for what decision

| User | Decision the pipeline supports |
| --- | --- |
| Retention team | Which customers to call or offer a discount this week (a ranked list by churn probability) |
| Product / pricing | Which plans and services to change (for example, push month-to-month customers to yearly contracts) |
| Operations | Is the data arriving complete and on time? (quality checks and the Prefect dashboard) |

Missing a churner costs more than a wasted offer, so the model is judged on **recall of churners**
first, with precision and ROC-AUC alongside. Plain accuracy is misleading here: predicting "No" for
everyone is already 73 % accurate.

## The dataset

| Item | Value |
| --- | --- |
| Name | Telco Customer Churn (IBM sample data, also published on Kaggle) |
| Source | `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv` |
| Size | 7,043 customers (rows) × 21 columns |
| Id | `customerID` (unique, no repeats) |
| Target | `Churn`: 1,869 Yes (26.5 %) / 5,174 No (73.5 %) |
| Numeric features (3) | `tenure` (months, 0 to 72), `MonthlyCharges` (18.25 to 118.75), `TotalCharges` (18.80 to 8,684.80) |
| Categorical features (16) | demographics (`gender`, `SeniorCitizen`, `Partner`, `Dependents`), services (`PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`), account (`Contract`, `PaperlessBilling`, `PaymentMethod`) |
| Data issues found | 11 blank `TotalCharges` (customers with `tenure = 0`, not billed yet): loaded as missing and imputed. No duplicate rows, no repeated ids, no values outside 1.5 × IQR. |

**Why 7,043 rows are enough:** with 1,869 churners there are well over 100 positive examples per
feature even after one-hot encoding (about 40 columns), which is plenty for a baseline logistic
regression and for stable correlation and chi-square statistics. The pipeline also runs in a
"growing batch" mode (1,000 rows, then 250 more every run) to show data arriving over time.

## Questions the EDA must answer

1. **Contract:** how much higher is churn on month-to-month contracts than on one- and two-year
   contracts? (First look: 42.7 % vs 11.3 % vs 2.8 %.)
2. **Tenure:** do new customers churn more, and in which tenure band does the risk drop?
   (First look: 47.4 % in the first year, 9.5 % after four years.)
3. **Services and billing:** do higher monthly charges, fibre-optic internet, no tech support or
   electronic-check payment go together with churn, and which features rank highest in importance?

## What "done" looks like

- Every run (every 2 minutes) produces: quality checks, cleaning numbers (rows in → rows out,
  missing values filled), EDA tables and charts, and a trained model with its metrics.
- The retention team can call `POST /predict` with a customer's raw fields and get a churn
  probability.
- Operations can see every run's state, logs and artifacts on the Prefect Cloud dashboard and
  through its REST API.
