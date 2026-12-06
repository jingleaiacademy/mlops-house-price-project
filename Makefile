# One command per phase. In the workshop: `make phase3`, `make phase7` ...
PY := python
P  := cd phases && $(PY)
.PHONY: help check phase1 phase2 phase3 phase4 phase5 phase6 phase7 phase8 phase9 phase10 serve docker k8s predict phase11 phase12 phase13 ci phase14 ui all reset

help:
	@echo "make check                check the setup is ready (Python, libraries, Docker)"
	@echo "make phase1 ... phase14   run one phase"
	@echo "make all                  run the whole project end to end"
	@echo "make ui                   open the MLflow UI (port 5000)"
	@echo "make reset                start again from a clean slate"

check:
	@printf "\n=== Setup check ===\n"
	@$(PY) --version
	@$(PY) -c "import pandas, sklearn, mlflow, evidently, fastapi; print('libraries: OK (pandas, scikit-learn, mlflow, evidently, fastapi)')" 2>/dev/null \
	  || (echo "libraries: MISSING -> run: pip install -r requirements.txt   (or rebuild the codespace: README > If the setup failed)"; exit 1)
	@docker info >/dev/null 2>&1 && echo "docker: OK" \
	  || (echo "docker: NOT RUNNING -> needed for Phase 10. Rebuild the codespace: README > If the setup failed"; exit 1)
	@echo "ready: start with make phase1"

phase1:  ; @printf "\n=== Phase 1: Business Understanding ===\n" && cat project.yaml && printf "\n-> phases 9, 11, 12 and the CI tests read success_criteria from this file\n"
phase2:  ; @$(P) p02_collect.py
phase3:  ; @$(P) p03_validate.py
phase4:  ; @$(P) p04_explore_clean.py
phase5:  ; @$(P) p05_features.py
phase6:  ; @$(P) p06_model_code.py
phase7:  ; @$(P) p07_train.py
phase8:  ; @$(P) p08_register.py
phase9:  ; @$(P) p09_evaluate.py
phase10:
	@$(P) p10_export.py
	@$(MAKE) --no-print-directory docker predict
phase11: ; @$(P) p11_monitor.py
phase12: ; @$(P) p12_retrain.py
phase13: ; @printf "\n=== Phase 13: CI/CD Automation ===\n" && cat .github/workflows/mlops-pipeline.yml && printf "\n--- running the same pipeline locally ---\n" && $(MAKE) --no-print-directory ci
phase14: ; @$(P) p14_governance.py

docker:
	@docker rm -f house-price-api >/dev/null 2>&1 || true
	docker build -q -t house-price-api serving/
	docker run -d --name house-price-api -p 8000:8000 house-price-api
	@# wait until the API answers /health (like a readiness probe), up to 60 s, instead of a fixed sleep
	@for i in $$(seq 1 60); do curl -sf localhost:8000/health >/dev/null 2>&1 && exit 0; sleep 1; done; \
	  echo "API did not become ready in 60 s: check 'docker logs house-price-api'"; exit 1
serve:   ; cd serving && uvicorn app:app --host 0.0.0.0 --port 8000
predict:
	curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" \
	  -d '{"size_sqft": 1800, "bedrooms": 3, "age_years": 10}' && echo
k8s:     ; @cat k8s/deployment.yaml
ui:      ; mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000

# What the CI pipeline runs on every push (Phase 13)
ci: phase2 phase3 phase4 phase5 phase6 phase7 phase8 phase9
	@cd phases && $(PY) p10_export.py
	$(PY) -m pytest -q tests

all: phase1 phase2 phase3 phase4 phase5 phase6 phase7 phase8 phase9 phase10 phase11 phase12 phase14

reset:
	rm -rf mlflow.db mlruns phases/mlruns data/raw data/*.csv reports/* serving/model
	@echo "clean slate. start with: make phase1"
