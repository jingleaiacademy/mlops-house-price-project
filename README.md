# MLOps Project: House Price Prediction, Data to Production in 14 Phases

**Built by [JingleAI Academy](https://jingleaiacademy.com/?utm_source=github&utm_medium=readme&utm_campaign=mlops_project) for the live MLOps Workshop.**
Author: **Nageswara Rao P**, Founder, JingleAI Academy · 18+ years in DevOps · 8,000+ engineers trained

> Want to build this end to end with a trainer, plus LLMOps and 4 production-grade projects?
> **[Join the free MLOps Workshop](https://jingleaiacademy.com/mlops-workshop/?utm_source=github&utm_medium=readme&utm_campaign=mlops_project)** ·
> **[See the MLOps Certification Program – Master Course](https://jingleaiacademy.com/courses/mlops-course-training/?utm_source=github&utm_medium=readme&utm_campaign=mlops_project)** (Python & LLMOps included)

---

One small app, carried through the **complete MLOps lifecycle**: an app that prices any house.

You type in a house (1,800 sq ft, 3 bedrooms, 10 years old) and the app says **$445,000**. This guide shows you every step behind that number: from agreeing the goal, to cleaning the data, training and approving the model, putting it live in a container, catching it when it goes wrong, and fixing it automatically.

**Every phase is one file and one command.** This is the same project from the live workshop. Follow this guide step by step to practise it on your own.

## Contents

- [The 14 phases at a glance](#the-14-phases-at-a-glance)
- [Step 0: Open the project (no installs)](#step-0-open-the-project-no-installs)
- [How to use this guide](#how-to-use-this-guide)
- Phases: [1](#phase-1-business-understanding) · [2](#phase-2-data-collection) · [3](#phase-3-data-validation) · [4](#phase-4-explore--clean) · [5](#phase-5-feature-engineering) · [6](#phase-6-model-development) · [7](#phase-7-model-training) · [8](#phase-8-package--register) · [9](#phase-9-evaluate--approve) · [10](#phase-10-deployment) · [11](#phase-11-monitoring) · [12](#phase-12-retraining) · [13](#phase-13-cicd-automation) · [14](#phase-14-governance)
- [Handy commands](#handy-commands)
- [Troubleshooting](#troubleshooting)
- [Project layout](#project-layout)

## The 14 phases at a glance

| # | Phase | Run | What you'll see | Tools |
|---|---|---|---|---|
| 1 | Business Understanding | `make phase1` | The goal and the target: error within 5% | YAML |
| 2 | Data Collection | `make phase2` | 3 sources joined into one table, with a data fingerprint | pandas |
| 3 | Data Validation | `make phase3` | Bad rows caught automatically: negative size, missing price, duplicates | pandas |
| 4 | Explore & Clean | `make phase4` | Size vs price chart, a $5 typo removed | pandas, matplotlib |
| 5 | Feature Engineering | `make phase5` | "2,040 sq ft" → 2040, year built → age | pandas |
| 6 | Model Development | `make phase6` | The model code, unit-tested | scikit-learn |
| 7 | Model Training | `make phase7` | price ≈ $199 × size + $15,193 × beds − $998 × age + $50,581 | MLflow Tracking |
| 8 | Package & Register | `make phase8` | v1 in the model registry, status *candidate* | MLflow Registry |
| 9 | Evaluate & Approve | `make phase9` | 3.1% error on 2,000 unseen houses → v1 *approved* | MLflow |
| 10 | Deployment | `make phase10` | Docker container, `/predict` returns **$445,000** | FastAPI, Docker, Kubernetes |
| 11 | Monitoring | `make phase11` | 3 months later: error 9.6%, drift report, alert | Evidently, Prometheus |
| 12 | Retraining | `make phase12` | Same code, latest data → v2 (3.1% error) promoted | MLflow |
| 13 | CI/CD Automation | `make phase13` | The whole pipeline on every push | GitHub Actions |
| 14 | Governance | `make phase14` | Who approved which version, from which data and code | MLflow, model card |

The phases come in 5 groups:

- **Scoping:** phase 1
- **Data:** phases 2–5
- **Modeling:** phases 6–9
- **Deployment & Ops:** phases 10–12
- **Cross-cutting:** phases 13–14, which run underneath everything

---

## Step 0: Open the project (no installs)

You need only a browser and a free GitHub account.

1. On this repo's page, click the green **Code** button.
2. Open the **Codespaces** tab and click **Create codespace on main**.
3. Wait 2–3 minutes. VS Code opens in your browser, and the terminal at the bottom installs everything by itself. It takes about 2–3 minutes the first time, and is quick after that.
4. When the terminal shows a prompt, check everything is ready:

   ```bash
   make check
   ```

   ```text
   === Setup check ===
   Python 3.12.x
   libraries: OK (pandas, scikit-learn, mlflow, evidently, fastapi)
   docker: OK
   ready: start with make phase1
   ```

   If it says **MISSING** or **NOT RUNNING**, the codespace didn't set up properly. See [If the setup failed](#if-the-setup-failed) below.

5. To see every command, run `make help`.

You're ready. Go to [Phase 1](#phase-1-business-understanding).

> **Tips for every phase:**
> - Run `clear` before each `make phaseN`, so each phase's output starts on a clean screen.
> - If the output is taller than the terminal, click the **⤢ Maximize Panel** icon at the top right of the terminal panel (click it again to restore).
> - If a new file (a chart, a report) doesn't show in the file list, click the **⟳ Refresh Explorer** icon at the top of the Explorer.

> **Prefer your own machine?** Install Python 3.12+ and Docker, clone this repo, then run `pip install -r requirements.txt`.

### Why there's nothing to install: `.devcontainer/devcontainer.json`

This is infrastructure as code for your laptop. One file, and everyone gets the exact same environment. When the codespace is created, it:

- starts from a **Python 3.12** image on Debian bookworm (`mcr.microsoft.com/devcontainers/python:3.12-bookworm`)
- adds **Docker** (`docker-in-docker`), used in Phase 10 to build and run the API container
- runs `pip install -r requirements.txt` automatically: MLflow, scikit-learn, pandas, Evidently, FastAPI, pytest and the rest, with pinned versions
- opens port **5000** (MLflow UI) and port **8000** (House Price API)

Open `.devcontainer/devcontainer.json` in the file list to see it.

### If the setup failed

Sometimes the codespace's container fails to build. Codespaces then opens a **recovery container** instead: a basic Linux box that ignores `devcontainer.json`. It looks normal, but the libraries aren't installed and Docker isn't set up. You'll notice it when:

- `make check` says `libraries: MISSING` or `docker: NOT RUNNING`, or
- a phase fails with `ModuleNotFoundError: No module named 'pandas'` (or `mlflow`)

To see why, look at the end of the setup log:

```bash
grep -n -i "error" /workspaces/.codespaces/.persistedshare/creation.log | tail -5
```

To fix it, **rebuild the container**:

1. Run `git pull` to get the latest `devcontainer.json`.
2. Press `Cmd + Shift + P` (Mac) or `Ctrl + Shift + P` (Windows/Linux), type **Codespaces: Full Rebuild Container**, and press Enter.
3. Wait 3–5 minutes, then run `make check` again.

Or delete the codespace (**Code → Codespaces → … → Delete**) and create a new one.

> **Why it happened in this project:** the plain `python:3.12` image moved to the newest Debian release, where the Docker-in-Docker installer fails. The project now pins `python:3.12-bookworm`, which installs cleanly. If you still need to continue in a recovery container for Phases 1–9, run `pip install -r requirements.txt`. Phase 10 needs Docker, so for that you have to rebuild.

---

## How to use this guide

Run the phases **in order, 1 to 14**. Each phase uses what the one before it made.

Every phase below has the same parts:

- **The idea:** what this step is, in plain words
- **Open:** the file to look at
- **Run:** the one command to type
- **You'll see:** the real output (your numbers should match)
- **What to notice:** the point of the step
- **In real teams:** how the same step is done at a company

If anything goes wrong, run `make reset` and start again from Phase 1. Nothing can break.

---

## Phase 1: Business Understanding

**The idea:** Before any data or code, agree what you're building and how you'll know it works. "Let's build an AI model" is not a goal. "Price any house within 5% of what it really sells for, in under 100 ms" is a goal. If you're from DevOps, this is like agreeing an SLO before you build a service.

In a real company, Phase 1 is meetings and a short project brief (in Confluence or Jira), agreed by the Product Manager, the business owner, the data lead and the ML lead. The agreed numbers then go into a config file in the repo, so the pipeline can enforce them. That file is `project.yaml`.

**Open:** `project.yaml`

**Run:**

```bash
make phase1
```

**You'll see:**

```text
=== Phase 1: Business Understanding ===
# Phase 1 - Business Understanding: agree the goal BEFORE any data or code.
# The pipeline reads these numbers. Change a target HERE (in Git, with a review), not in code.
project: House Price Prediction App
goal: Give buyers and sellers an instant, fair price for any house.
success_criteria:
  max_error_pct: 5             # accuracy: average error within 5% of the real sale price (MAPE)
  max_latency_ms: 100          # speed: a price in under 100 ms
  retrain_above_error_pct: 5   # freshness: retrain when live error goes above 5%
users: [home buyers, sellers, the app's backend]
owner: Product Manager
inputs: [size_sqft, bedrooms, age_years]
output: estimated_price (USD)

-> phases 9, 11, 12 and the CI tests read success_criteria from this file
```

**What to notice:** Look at `success_criteria`:

- `max_error_pct: 5`: a model must be within **5%** to be approved (Phase 9 and Phase 12)
- `max_latency_ms: 100`: the API must answer in under **100 ms** (checked by the CI tests in Phase 13)
- `retrain_above_error_pct: 5`: raise an alert when live error goes above **5%** (Phase 11)

These numbers aren't typed anywhere in the code. `phases/common.py` reads them from this file. So `project.yaml` isn't just a note: it's the **contract** every later phase is tested against.

**Try it yourself (after Phase 9):** change the target and watch the release gate react.

1. In `project.yaml`, change `max_error_pct: 5` to `max_error_pct: 3`, and save.
2. Run `make phase9`. The same model, with 3.1% error, now **fails**: `FAIL -> 3.1% is above the 3% target. v1 stays a candidate.`
3. Change it back to `5`, and run `make phase9` again. It **passes**.

The model didn't change. The agreement did. That's why changes to this file go through Git and a review.

**In real teams:** the Product Manager agrees this with the business owner, the data lead and the ML lead.

---

## Phase 2: Data Collection

**The idea:** The data comes from 3 different places, like in a real company:

- property records (size, year built, location)
- listings (bedrooms, garage)
- past sales (the price each house really sold for)

We join them into one table, then take a **fingerprint** of it. That way, every model can record exactly which data it learned from.

**Open:** `data/sources/` (the 3 CSV files) and `phases/p02_collect.py`

**Run:**

```bash
make phase2
```

**You'll see:**

```text
=== Phase 2: Data Collection ===
property_records : 10,002 rows
listings         : 10,002 rows
past_sales       : 10,002 rows

joined table     : 10,002 rows -> data/raw/house_sales.csv
 house_id   size_sqft  year_built  location  bedrooms garage  sold_price  sold_date
        1 2,040 sq ft        1994 Outskirts         3    Yes    479000.0 2026-02-20
        2 1,430 sq ft        1994  Downtown         3     No    344000.0 2025-12-27
        3 2,240 sq ft        1976  Downtown         3    Yes    486000.0 2025-09-07
data version (fingerprint): 7a999f927222  <- every model will record which data it learned from
in real teams: Airflow runs this daily, data lands in S3, DVC versions it
```

**What to notice:**

- Size is still text ("2,040 sq ft"). We fix that in Phase 5.
- `sold_price` is the **answer** the model will learn to predict.
- The fingerprint `7a999f927222` is a version number for the data, like a Git commit for code.

**In real teams:** Airflow runs this every day, the data lands in S3 or GCS, and DVC versions it.

---

## Phase 3: Data Validation

**The idea:** Bad data makes a bad model, quietly. So before anything learns from the data, automatic checks reject the broken rows. It's the same idea as a quality gate in a CI pipeline.

**Open:** `phases/p03_validate.py` (the rules are at the top)

**Run:**

```bash
make phase3
```

**You'll see:**

```text
=== Phase 3: Data Validation ===
FAIL  size must be positive            1 row(s)
FAIL  price (the answer) is missing    1 row(s)
FAIL  bedrooms must be 1-10            1 row(s)
FAIL  duplicate sale                   2 row(s)

9,997 rows passed, 5 rejected -> reports/rejected_rows.csv
```

**What to notice:**

- **5 bad rows were stopped** before they could reach the model.
- Open `reports/rejected_rows.csv` to see exactly which rows failed.

**In real teams:** tools like Great Expectations or Pandera run these checks on every new batch of data.

---

## Phase 4: Explore & Clean

**The idea:** Look at the data before you trust it. Do bigger houses really cost more? Are there any strange values that the rules in Phase 3 didn't catch?

**Open:** `phases/p04_explore_clean.py`

**Run:**

```bash
make phase4
```

**You'll see:**

```text
=== Phase 4: Explore & Clean ===
       size_num  bedrooms  year_built  sold_price
count    9997.0    9997.0      9997.0      9997.0
mean     1896.0       3.0      2000.0    447159.0
std       452.0       1.0        14.0    103662.0
min       600.0       1.0      1976.0         5.0
25%      1600.0       2.0      1988.0    378000.0
50%      1890.0       3.0      2000.0    446000.0
75%      2190.0       4.0      2013.0    517000.0
max      3710.0       6.0      2025.0    857000.0

size vs price correlation: 0.97  (close to 1 = strong)
typo prices removed (< $50,000): 1 -> [5.0]
clean rows: 9,996 -> data/clean.csv   chart -> reports/size_vs_price.png
```

**What to notice:**

- Look at `min` under `sold_price`. One house "sold" for **$5**. That's a typo, and it passed the rules in Phase 3. Only looking at the data caught it, so it has been removed.
- The size vs price correlation is **0.97**, which is very strong: bigger houses really do cost more.
- Open `reports/size_vs_price.png` in the file list to see the chart. If it isn't listed yet, click **⟳ Refresh Explorer**.
- The summary table is tall. Maximize the terminal panel (**⤢**) to see all of it, including the `count` row.

**How to read the summary table:** each column is one field (size, bedrooms, year built, price). Each row is one statistic:

| Row | Meaning | Here |
|---|---|---|
| `count` | how many houses have a value | 9,997: nothing missing |
| `mean` | the average | about 1,900 sq ft, 3 bedrooms, built 2000, $447K |
| `std` | how spread out the values are | prices vary by about $100K |
| `min` / `max` | the smallest / largest value | **min price $5** ← the typo |
| `25%` / `50%` / `75%` | a quarter / half / three-quarters of houses are below this | the middle house (50%) is 1,890 sq ft and sold for $446K |

**Correlation, in plain words:** one number between −1 and +1 that says how closely two things move together.

| Value | Meaning | Example |
|---|---|---|
| +1 | always move together | distance driven vs fuel used |
| 0 | no relationship | shoe size vs exam marks |
| −1 | always move opposite | a car's age vs its resale value |

Here it's **0.97**: a bigger house nearly always sells for more. Before any training, we already know size will be the strongest input (Phase 7 confirms it: about $199 per sq ft). Correlation shows that two things move together, not that one causes the other. Here the cause is obvious, but that isn't always true.

**The $5 typo:** any price under **$50,000** is treated as a data-entry mistake. Exactly one house matched: house 30, 2,090 sq ft, "sold" for **$5**. The cheapest real house in the data sold for $130,000. It passed Phase 3 because a price *existed*; only looking at the numbers shows it's absurd. Left in, it would pull the learned formula down and make every prediction slightly worse. $50,000 is a **business rule**: a safe line well below any real house here, agreed the same way as the 5% target in Phase 1. Some teams use a statistical rule instead ("far outside the normal range").

**How to read the chart** (`reports/size_vs_price.png`, "Bigger house, higher price"):

- **Each green dot is one sale.** Left to right is the size (600 to 3,700 sq ft); bottom to top is the price in $ thousands.
- **The tight band rising to the right** is what a 0.97 correlation looks like: bigger house, higher price, in almost a straight line. Because the pattern is a straight line, a straight-line model (linear regression) is the right choice in Phase 6.
- **The band has some thickness:** houses of the same size don't all sell for the same price. Bedrooms and age explain part of that, which is why the model uses them too.
- **One lonely dot sits near $0, at about 2,000 sq ft.** That's the $5 house. The chart is drawn *before* cleaning, so you can see the typo with your own eyes.

**You don't read every row.** Nobody reads 10,000 rows, let alone millions. "Looking at the data" means looking at **summaries and charts**: 8 numbers per column and one chart of 9,997 dots. A strange value stands out immediately, like `min = 5.0`, or a dot far from the cloud.

Then the finding becomes a **rule**. Here it's `sold_price < $50,000 → remove`, and it runs automatically on every new batch from then on. The real-world cycle is:

1. **Look** at summaries and charts.
2. **Find** bad data the rules didn't catch.
3. **Turn it into a rule** (often moved into Phase 3 validation).
4. **Automate** it in the pipeline.

In real teams, data profiling reports (such as ydata-profiling or Evidently's data quality report) and statistical outlier rules (IQR, z-score) do the summarising. Phase 11 then watches these summaries over time.

**In real teams:** data scientists do this in Jupyter notebooks before any model is built.

---

## Phase 5: Feature Engineering

**The idea:** A model only understands numbers. So we turn raw data into clean numeric **features**:

- "2,040 sq ft" becomes `2040`
- year built 1994 becomes age `32`
- location "Outskirts" becomes `0`

**Open:** `phases/p05_features.py`

**Run:**

```bash
make phase5
```

**You'll see:**

```text
=== Phase 5: Feature Engineering ===
before: {'size_sqft': '2,040 sq ft', 'year_built': 1994, 'location': 'Outskirts'}
after:  {'size_sqft': 2040, 'age_years': 32, 'location_code': 0}

features our simple model uses: ['size_sqft', 'bedrooms', 'age_years']   target: sold_price
9,996 rows -> data/features.csv
```

**What to notice:**

- The model uses **3 inputs**: size, bedrooms and age.
- It predicts **1 output**: the price.
- The location codes are Outskirts 0, Suburb 1 and Downtown 2.

**In real teams:** features like these are often stored in a feature store such as Feast, so training and the live app use exactly the same values.

---

## Phase 6: Model Development

**The idea:** A developer writes the model **code**, but the **data** writes the numbers inside it. Our code is just 3 lines. Like any code, it gets a unit test before it's trusted.

**Open:** `phases/model.py` (look at `build_model()`)

**Run:**

```bash
make phase6
```

**You'll see:**

```text
=== Phase 6: Model Development ===
def build_model():
    # Our choice: linear regression = "find the best straight line". Simple and explainable.
    return LinearRegression()

unit test on 5 rows -> learned $ per sq ft: 200 (expected 200)
PASS: the code learns correctly. Commit it to Git, open a pull request.
```

**What to notice:**

- The unit test makes 5 tiny houses where the answer is known: **$200 per sq ft**.
- The model has to learn that number by itself, and it does, so the test passes.
- That proves the code works before we give it real data.

**In real teams:** this code goes through Git, a pull request and code review, just like application code.

---

## Phase 7: Model Training

**The idea:** Training is where the model learns. It looks at 7,996 past sales, guesses a price, checks how wrong it was, adjusts, and repeats. What comes out is a **formula**. MLflow records everything about the run: the settings, the results, the data fingerprint and the code commit.

**Open:** `phases/p07_train.py` and the `train()` function in `phases/model.py`

**Run:**

```bash
make phase7
```

**You'll see:**

```text
=== Phase 7: Model Training ===
trained on 7,996 sales
learned formula:
  price = $199 x size + $15,193 x beds -998 x age + $50,581
train error (MAPE): 3.2%
MLflow run id: <a long id>  -> open the MLflow UI (make ui) to see params, metrics, model
```

**What to notice:**

- Nobody wrote this formula. The model found it in the data: about **$199 per sq ft**, **+$15,193 per bedroom** and **−$998 for each year of age**.
- The 1,800 sq ft house: $199 × 1,800 + $15,193 × 3 − $998 × 10 + $50,581 ≈ **$445,000**.
- Why 7,996 sales? The other 2,000 houses (20%) are kept hidden for the test in Phase 9.

**See it in MLflow:** run `make ui`, then open the **Ports** tab at the bottom of VS Code and click the globe icon next to port **5000**. Go to Experiments → **house-price** → run **v1-initial**. You'll see:

- **Parameters:** algorithm, rows, data file, `data_sha256`, `git_commit`
- **Metrics:** `train_mape` and the learned weights
- **Artifacts:** the saved model

Press `Ctrl + C` in the terminal to stop the UI when you're done.

**In real teams:** MLflow Tracking, or the same feature in SageMaker or Vertex AI.

---

## Phase 8: Package & Register

**The idea:** The trained model becomes a **versioned file** in a **model registry**. It's labelled with the exact data and code it came from. Its status is **candidate**: not tested yet, not live. This is like pushing `app.jar` to Nexus or a Docker image to a registry.

**Open:** `phases/p08_register.py`

**Run:**

```bash
make phase8
```

**You'll see:**

```text
=== Phase 8: Package & Register ===
registered house-price-model version v1  status: candidate
  trained on data data/features.csv (sha f3ec8d95fd26), code commit <your commit id>
```

**What to notice:**

- The model is **v1**, and it has a status.
- It records the exact data (`sha f3ec8d95fd26`) and code commit it came from.
- Your commit id will be different from the one in the workshop. That's normal.

**See it in MLflow:** `make ui` → **Models** → **house-price-model** → **Version 1**. Its tags show `status: candidate`.

**In real teams:** MLflow Model Registry, SageMaker Model Registry or Vertex AI Model Registry.

---

## Phase 9: Evaluate & Approve

**The idea:** This is the release gate. We test the candidate on **2,000 houses it has never seen** and compare its error with the 5% target from Phase 1. If it passes, v1 is **approved** and becomes the **champion**, the version allowed to go live. If it fails, it stays a candidate.

**Open:** `phases/p09_evaluate.py`

**Run:**

```bash
make phase9
```

**You'll see:**

```text
=== Phase 9: Evaluate & Approve ===
 size_sqft  bedrooms  age_years  predicted  sold_price
      2090         3         50   462000.0    441000.0
       980         2         29   247000.0    239000.0
      2050         1          7   467000.0    476000.0

average error on 2,000 unseen houses: 3.1%   target: <= 5% (project.yaml)
PASS -> v1 approved by Nageswara Rao P, alias 'champion' now points to v1
```

**What to notice:**

- **Predicted** sits next to the **real** sold price, for houses the model never saw.
- An average error of **3.1%** is within the 5% target from `project.yaml`, so v1 passes.
- The approval records **who** approved it.

**See it in MLflow:** Models → house-price-model → Version 1 now has the alias **@champion** and `status: approved`.

**In real teams:** a person (the ML lead or the business owner) signs off, often through a pull request or an approval step in the pipeline.

---

## Phase 10: Deployment

**The idea:** The app's backend never trains anything. It just loads the **approved** model and answers in milliseconds. The model is put in a **Docker container**, like any microservice, and the same container can run on **Kubernetes**.

**Open:**

- `phases/p10_export.py`
- `serving/app.py`, the API (`/predict`, `/health`, `/metrics`)
- `serving/Dockerfile`
- `k8s/deployment.yaml`

**Run:**

```bash
make phase10
```

This does 3 things:

1. Pulls the champion model from the registry.
2. Builds the Docker image and starts the container.
3. Waits until the API answers `/health`, like a Kubernetes readiness probe. The API needs a few seconds to load the model.
4. Asks it for a price.

**You'll see:**

```text
=== Phase 10: Deployment ===
pulled house-price-model v1 (champion) -> serving/model/model.joblib
next: docker build -t house-price-api serving/  &&  docker run -p 8000:8000 house-price-api
docker build -q -t house-price-api serving/
sha256:<image id>
docker run -d --name house-price-api -p 8000:8000 house-price-api
<container id>
curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"size_sqft": 1800, "bedrooms": 3, "age_years": 10}' && echo
{"estimated_price":445000,"model_version":1,"latency_ms":18.3}
```

The first Docker build takes a minute or two; after that it's cached and takes seconds. Your image and container ids will differ. `latency_ms` is usually 5–20 ms, well under the 100 ms target from Phase 1. The API does one dummy prediction when it starts (a **warm-up**, see `serving/app.py`), so even the first request is fast. Production services do the same.

**What to notice:**

- **$445,000** for the 1,800 sq ft house, from model **v1**, in milliseconds.
- The API says which model version answered. That matters later, in Phase 12.

**Open the app:** the container also serves a small **House Price App** web page.

1. Open the **Ports** tab, find port **8000 (House Price API)**, and click the 🌐 globe icon.
2. The app opens with 1,800 sq ft, 3 bedrooms and 10 years already filled in. Click **Get price**: **$445,000 · Model v1**.
3. Try other houses. Try a bad value too (size 0, or 12 bedrooms): the API rejects it instead of guessing.

The page calls the same `POST /predict` as `curl`. It's in `serving/index.html` and is served by `serving/app.py` at `/`, from the same container, so it's deployed and versioned together with the API.

**Try it yourself:**

- Ask for another price: `make predict`, or change the numbers in the `curl` command above.
- Add `/docs` to the app's address for the API's own test page, where you can try every endpoint.
- Visit `/health` for the health check, and `/metrics` for the numbers Prometheus collects in production.
- See how it would run on Kubernetes (3 replicas, health probes, Prometheus scraping): `make k8s`.

**In real teams:** the image goes to a container registry and is deployed to Kubernetes (or KServe, SageMaker or Vertex AI endpoints) with canary releases and autoscaling.

---

## Phase 11: Monitoring

**The idea:** Three months later, no code has changed, but the world has: houses got bigger and prices went up. Is the model still right? We check two things:

1. **Accuracy:** compare the model's prices with what 3,000 new houses really sold for.
2. **Drift:** compare the new data with the data the model learned from, using Evidently.

**Open:** `phases/p11_monitor.py` and `data/new/sales_3_months_later.csv`

**Run:**

```bash
make phase11
```

**You'll see:**

```text
=== Phase 11: Monitoring ===
model in production: v1
same 1,800 sq ft house -> model still says $444,637
live error on 3,000 new sales: 9.6%   (target <= 5%)
columns that drifted: 3 of 4 [...] -> reports/drift_report.html
ALERT: model error above target. Trigger retraining (Phase 12).
```

**What to notice:**

- The model still says about **$445K** for the same house, but the market has moved.
- Live error jumped from **3.1% to 9.6%**, which breaks the 5% target. **Nothing crashed.** The API is up and answering, just wrongly. This is why models need their own monitoring.
- **Drift:** 3 of the 4 columns changed. For example, the typical (median) house size went from 1,890 to 2,130 sq ft.
- To see the full Evidently drift report, right-click `reports/drift_report.html` in the file list → **Download**, then open it in your browser.

**How to read the drift report:**

- **Top:** *Dataset Drift is detected*: **4** columns, **3** drifted, share **0.75**. Dataset drift means more than half of the columns drifted.
- **Each row is one column.** *Reference Distribution* is the data the model learned from. *Current Distribution* is the last 3 months. Compare the two histograms: for `size_sqft` and `sold_price`, the shape has moved toward bigger, pricier houses.
- **Stat Test and Drift Score:** how different the two shapes are. Evidently picks the test by column type: Wasserstein distance for numbers, Jensen-Shannon distance for categories like `bedrooms`. Above the threshold, the column is **Detected**.
- **Here:** `sold_price`, `size_sqft` and `bedrooms` drifted. `age_years` did **not**, so the problem isn't the age of the houses. They got bigger and pricier.
- An alert file was written: `reports/ALERT_retrain_needed.txt`.

**In real teams:** Evidently or similar tools run on a schedule, Prometheus and Grafana watch the API (`/metrics`), and an alert triggers retraining.

---

## Phase 12: Retraining

**The idea:** The world moved, so the model has to move with it. We use the **same code** from Phase 6 on the **latest data**, which gives a new version, **v2**. Then v1 and v2 are tested on the same recent houses. If v2 is better and within 5%, it's promoted, and v1 is retired.

**Open:** `phases/p12_retrain.py`

**Run:**

```bash
make phase12
```

**You'll see:**

```text
=== Phase 12: Retraining ===
trigger: live MAPE 9.6% > 5.0%
retrained on 2,400 latest sales -> registered v2 (candidate)
price per sq ft: v1 learned ~$199  ->  v2 learned $226
error on 600 recent unseen houses:  v1 = 9.6%   v2 = 3.1%
PROMOTED: champion v1 -> v2. Same 1,800 sq ft house now: $490,014
next: make phase10 to redeploy, or let the CI/CD pipeline do it (Phase 13)
```

**What to notice:**

- v2 learned the new market: **$226 per sq ft**, up from $199.
- On recent houses, v1 is 9.6% wrong and v2 is 3.1%, so **v2 wins** and becomes the champion.
- **No code changed.** Only the data did. That's the MLOps loop: monitor, retrain, register, test, promote.

**Now redeploy v2:**

```bash
make phase10
```

The API now answers `{"estimated_price":490000,"model_version":2,...}`. That's the same house with a new price, from the new model.

**See it in the app:** refresh the House Price App page (port 8000). The badge now says **Live · model v2**. Click **Get price** for the same house: **$490,000 · Model v2**. Same app, same house, new model, and no app code changed.

**In real teams:** retraining is triggered automatically by the monitoring alert or a schedule, often as an Airflow or Kubeflow pipeline.

---

## Phase 13: CI/CD Automation

**The idea:** So far you've run each phase by hand. In a real team, **a pipeline runs them automatically** whenever data, code or settings change. It also runs every Monday morning to catch drift, and you can start it by hand at any time.

**Open:** `.github/workflows/mlops-pipeline.yml`

**Run:**

```bash
make phase13
```

This prints the pipeline file, then runs **the same steps locally**:

- phases 2–9
- the model export
- the automated tests in `tests/test_pipeline.py`

**You'll see:**

- the workflow file, starting with `name: mlops-pipeline`
- phases 2–9 running one after another, with the same output as above
- the tests finishing with `3 passed`

**What to notice:**

- **Triggers** (`on:`): a push to `data/`, `phases/`, `project.yaml`, `serving/` or `tests/`; every Monday at 8:00 AM IST (`cron`); or by hand from the Actions tab.
- **Steps:**
  1. Install everything.
  2. Run `make ci` (validate → clean → features → train → register → evaluate → test).
  3. Check for drift (phase 11).
  4. Build the Docker image.
  5. Save the reports.
- The 3 tests check that the data has no bad rows, that the champion meets the 5% target, and that the API returns a sensible price in under 100 ms and rejects bad input. Both targets come from `project.yaml`.
- **Note:** this pipeline doesn't deploy to a live cluster, because this project has none. `k8s/deployment.yaml` shows what that deployment would look like.

**See it on GitHub:** open the repo's **Actions** tab → **mlops-pipeline** to see real runs. They turn green in about 2 minutes. To run it yourself, **fork** the repo, open the Actions tab of your fork, and click **Run workflow**.

> **Note:** `make phase13` trains and registers a **new** version (v3) from the original data, and it becomes the champion. If you want the Phase 14 table to look exactly like the workshop (v1 retired, v2 live), run `make phase14` **before** `make phase13`, or run `make reset` and then phases 1–12 and 14.

**In real teams:** GitHub Actions, Jenkins or GitLab CI, with GitOps (Argo CD) deploying the approved model to Kubernetes.

---

## Phase 14: Governance

**The idea:** When real money depends on a model, you must be able to answer one question: **which model made this decision, trained on which data, from which code, and who approved it?** Phase 14 builds that audit trail from the registry and writes a **model card**.

**Open:** `phases/p14_governance.py`

**Run:**

```bash
make phase14
```

**You'll see** (after Phases 1–12; your code commit id will differ):

```text
=== Phase 14: Governance ===
version      status    test error  approved by      data                      data sha      code commit  run
v1           retired   3.10%       Nageswara Rao P  data/features.csv         f3ec8d95fd26  <commit>     v1-initial
v2  <- LIVE  approved  3.07%       Nageswara Rao P  data/features_latest.csv  6a10c5182f73  <commit>     v2-retrain

audit trail -> reports/MODEL_CARD.md  (every version traceable to its data, code and approver)
```

**What to notice:**

- **Every version** is traceable to its data fingerprint, its code commit, its test error and the person who approved it.
- v1 is **retired** and v2 is **LIVE**.
- Open `reports/MODEL_CARD.md` to see the model card: what the model is for, what it uses, and its version history. Click the **Open Preview** icon at the top right of the editor (or right-click the file → **Open Preview**) to see the table formatted.

**In real teams:** model cards, lineage in the registry and approval records are what auditors and risk teams ask for, especially in banking, insurance and healthcare.

---

**You just ran a complete MLOps project.** From a business question to a model that keeps itself right. That's MLOps.

---

## Handy commands

| Command | What it does |
|---|---|
| `make check` | Check the setup is ready (Python, libraries, Docker) |
| `make help` | List the commands |
| `make all` | Run phases 1–12 and 14 in one go |
| `make ui` | Open the MLflow UI on port 5000 (stop with `Ctrl + C`) |
| `make predict` | Ask the running API for the 1,800 sq ft house |
| `make k8s` | Show the Kubernetes deployment |
| `make ci` | Run the CI pipeline steps locally |
| `make reset` | Delete all results and start again from Phase 1 |

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'pandas'` (or `mlflow`) | The codespace is in a recovery container, or still installing. Run `make check`. If it says MISSING, see [If the setup failed](#if-the-setup-failed). |
| `\n` printed as text, or the first lines of output are missing | Pull the latest code (`git pull`). If lines are missing after resizing the terminal, run `clear` and the command again. |
| `FileNotFoundError` / `No such file` | You skipped a phase. Run the phases in order, or run `make reset` and start from Phase 1. |
| Your version numbers are v3, v4 … | You ran Phase 8 or 12 more than once. Each run registers a new version. Run `make reset` for a clean start. |
| The MLflow UI doesn't open | After `make ui`, use the **Ports** tab and click the globe icon next to port 5000. |
| `docker: Cannot connect to the Docker daemon` | Wait a minute after the codespace starts, then run `make check`. If Docker is still NOT RUNNING, the codespace is in a recovery container: see [If the setup failed](#if-the-setup-failed). On your own machine, start Docker Desktop. |
| `make: *** [Makefile:...: predict] Error 56` or `Error 7` after Phase 10 | The API wasn't ready when curl asked. `git pull` for the version that waits for `/health`, or just run `make predict` again. If it still fails, check `docker logs house-price-api`. |
| `port is already allocated` (8000) | The old container is still running. `make phase10` removes it automatically, or run `docker rm -f house-price-api`. |
| The codespace stopped | Codespaces stop when idle. Open it again from **Code → Codespaces**. Your files are still there. |

## Project layout

```
project.yaml                 Phase 1: goal and success criteria (the pipeline reads its targets from here)
data/sources/                raw sources (property records, listings, past sales)
data/new/                    sales 3 months later (for monitoring and retraining)
phases/p02 ... p14           one script per phase
phases/model.py              the model code (used by training AND retraining)
phases/common.py             shared settings (feature names, MLflow location; loads the targets from project.yaml)
serving/                     FastAPI app (API + House Price App page) + Dockerfile
k8s/deployment.yaml          the same container on Kubernetes (3 replicas)
.github/workflows/           the CI/CD/CT pipeline
.devcontainer/               the Codespaces setup (Python 3.12, Docker, libraries)
tests/                       automated checks: data, model, API
Makefile                     one command per phase
```

## Notes

- The data is synthetic but realistic, so the project runs anywhere with no downloads or cloud accounts.
- This is a **workshop-sized** project. In the [Master Course](https://jingleaiacademy.com/courses/mlops-course-training/?utm_source=github&utm_medium=readme&utm_campaign=mlops_project) you build the full version (EstateIQ) plus JingleKart AI, CreditWise fraud detection and an LLM/agent project, with DVC, Airflow, Kubeflow, KServe, SageMaker, Vertex AI and LLMOps.

⭐ **Star this repo** if it helped you, and share your run on LinkedIn tagging JingleAI Academy.

MIT License © 2026 Nageswara Rao P, JingleAI Academy
