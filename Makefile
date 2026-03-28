# Makefile for Customer Churn Analysis

.PHONY: help install data process train evaluate test clean all

help:
	@echo "Available commands:"
	@echo "  make install    - Install dependencies"
	@echo "  make data       - Download/verify data"
	@echo "  make process    - Run data processing"
	@echo "  make train      - Train models"
	@echo "  make evaluate   - Evaluate models"
	@echo "  make test       - Run tests"
	@echo "  make all        - Run full pipeline"
	@echo "  make clean      - Clean generated files"

install:
	pip install -r requirements.txt

data:
	mkdir -p data/raw
	@echo "Data should be placed in data/raw/customer_churn.xlsx"

process:
	python src/process.py

train:
	python src/train_model.py

evaluate:
	python src/evaluate.py

test:
	pytest tests/ -v --cov=src --cov-report=html

notebook:
	jupyter notebook notebooks/

all: process train evaluate

clean:
	rm -rf data/processed/*.pkl
	rm -rf models/*.pkl
	rm -rf docs/*.png
	rm -rf __pycache__ src/__pycache__ tests/__pycache__
	rm -rf .pytest_cache .coverage htmlcov
	rm -f metrics.json evaluation_metrics.json roc_curve.json

clean-all: clean
	rm -rf data/raw/customer_churn.xlsx
	rm -rf notebooks/.ipynb_checkpoints