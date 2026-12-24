.PHONY: install install-frontend test test-unit test-functional test-smoke \
        lint lint-frontend type-check complexity quality dev-backend dev-frontend \
        weights

install:
	pip install -e ".[dev]"
	pre-commit install

weights:
	python scripts/fetch_rfdetr_weights.py

install-frontend:
	cd frontend && npm install

dev-backend:
	uvicorn playreveal.api.main:app --reload --port 8000

dev-frontend:
	cd frontend && npm run dev

test:
	pytest

test-unit:
	pytest -m unit

test-functional:
	pytest -m functional

test-smoke:
	pytest -m smoke

lint:
	ruff check playreveal tests
	ruff format --check playreveal tests

lint-frontend:
	cd frontend && npm run lint

type-check:
	mypy playreveal

complexity:
	radon cc playreveal -n C -s

quality: lint type-check complexity test
