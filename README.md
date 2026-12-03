# MLOps Project: House Price Prediction, Data to Production in 14 Phases

**Built by [JingleAI Academy](https://jingleaiacademy.com/?utm_source=github&utm_medium=readme&utm_campaign=mlops_project) for the live MLOps Workshop.**
Author: **Nageswara Rao P**, Founder, JingleAI Academy · 18+ years in DevOps · 8,000+ engineers trained

> Want to build this end to end with a trainer, plus LLMOps and 4 production-grade projects?
> **[Join the free MLOps Workshop](https://jingleaiacademy.com/mlops-workshop/?utm_source=github&utm_medium=readme&utm_campaign=mlops_project)** ·
> **[See the MLOps Certification Program – Master Course](https://jingleaiacademy.com/courses/mlops-course-training/?utm_source=github&utm_medium=readme&utm_campaign=mlops_project)** (Python & LLMOps included)

---

One small app, carried through the **complete MLOps lifecycle**: an app that prices any house.
Every phase is one file and one command, so you can follow along live or on your own.

| # | Phase | Run | What you'll see | Tools |
|---|---|---|---|---|
| 1 | Business Understanding | `make phase1` | The goal and the target: error within 5% | YAML |
| 2 | Data Collection | `make phase2` | 3 sources joined into one table, with a data fingerprint | pandas |
| 3 | Data Validation | `make phase3` | Bad rows caught automatically: negative size, missing price, duplicates | pandas |
| 4 | Explore & Clean | `make phase4` | Size vs price chart, a $5 typo removed | pandas, matplotlib |
| 5 | Feature Engineering | `make phase5` | "1,800 sq ft" → 1800, year built → age | pandas |
| 6 | Model Development | `make phase6` | The model code, unit-tested | scikit-learn |
| 7 | Model Training | `make phase7` | price ≈ $200 × size + $15k × beds − $1k × age + $50k | MLflow Tracking |
| 8 | Package & Register | `make phase8` | v1 in the model registry, status *candidate* | MLflow Registry |
| 9 | Evaluate & Approve | `make phase9` | 3% error on 2,000 unseen houses → v1 *approved* | MLflow |
| 10 | Deployment | `make phase10` | Docker container, `/predict` returns **$445,000** | FastAPI, Docker, Kubernetes |
| 11 | Monitoring | `make phase11` | 3 months later: error 9.6%, drift report, alert | Evidently, Prometheus |
| 12 | Retraining | `make phase12` | Same code, latest data → v2 (3% error) promoted | MLflow |
| 13 | CI/CD Automation | `make phase13` | The whole pipeline on every push | GitHub Actions |
| 14 | Governance | `make phase14` | Who approved which version, from which data and code | MLflow, model card |

## Start in 1 minute (no installs)

1. Click **Code → Codespaces → Create codespace on main**.
2. Wait until the terminal is ready (dependencies install automatically).
3. Run `make phase1`, then `make phase2` … up to `make phase14`. Or `make all`.
4. `make ui` opens the MLflow UI on port 5000. The API runs on port 8000.

Prefer your own machine? Python 3.12+, Docker, then `pip install -r requirements.txt`.

## Project layout

```
project.yaml                 Phase 1: goal and success criteria
data/sources/                raw sources (property records, listings, past sales)
data/new/                    sales 3 months later (for monitoring and retraining)
phases/p02 ... p14           one script per phase
phases/model.py              the model code (used by training AND retraining)
serving/                     FastAPI app + Dockerfile
k8s/deployment.yaml          the same container on Kubernetes (3 replicas)
.github/workflows/           the CI/CD/CT pipeline
tests/                       automated checks: data, model, API
```

## Try the API

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"size_sqft": 1800, "bedrooms": 3, "age_years": 10}'
# {"estimated_price": 445000, "model_version": "1", "latency_ms": ...}
```

## Notes

- The data is synthetic but realistic, so the project runs anywhere with no downloads or cloud accounts.
- This is a **workshop-sized** project. In the [Master Course](https://jingleaiacademy.com/courses/mlops-course-training/?utm_source=github&utm_medium=readme&utm_campaign=mlops_project) you build the full version (EstateIQ) plus JingleKart AI, CreditWise fraud detection and an LLM/agent project, with DVC, Airflow, Kubeflow, KServe, SageMaker, Vertex AI and LLMOps.

⭐ **Star this repo** if it helped you, and share your run on LinkedIn tagging JingleAI Academy.

MIT License © 2026 Nageswara Rao P, JingleAI Academy
