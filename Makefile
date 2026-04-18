.PHONY: all data train eval test smoke clean

# Default to running tests
default: test

all: data train eval

data:
	python scripts/01_fetch_data.py
	python scripts/02_build_windows.py
	python scripts/03_generate_images.py

train:
ifdef CONDITION
ifdef SEED
	python scripts/04_train_condition.py --condition $(CONDITION) --seed $(SEED)
else
	@echo "Error: Must specify SEED when CONDITION is provided (e.g. make train CONDITION=V_P SEED=42)"
	@exit 1
endif
else
	python scripts/05_train_all.py
endif

eval:
	python scripts/06_evaluate_all.py
	python scripts/07_compile_results.py

test:
	pytest tests/unit tests/integration

smoke:
	pytest tests/smoke/test_full_pipeline.py -s

clean:
	rm -rf data/
	rm -rf checkpoints/
	rm -rf results/
	rm -rf .pytest_cache/
	find . -type d -name __pycache__ -exec rm -r {} +
