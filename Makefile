.PHONY: setup demo download train train-quick serve test lint mlflow docker-build docker-run clean

setup:        ## venv + packages + tests
	bash setup.sh

demo:         ## full pipeline on synthetic IEEE-CIS-shaped data
	fraud demo

download:     ## IEEE-CIS from Kaggle (needs ~/.kaggle/kaggle.json)
	fraud download

train-quick:  ## real data, 25% of cards, 4 tuning trials
	fraud train --quick

train:        ## real data, everything
	fraud train

serve:        ## API + demo page on http://localhost:8000
	fraud serve

test:
	pytest -v

lint:
	ruff check src tests

mlflow:       ## experiment tracking UI on http://localhost:5000
	mlflow ui --backend-store-uri sqlite:///mlflow.db

docker-build:
	docker build -t fraud-api .

docker-run:
	docker run --rm -p 8000:8000 fraud-api

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__
