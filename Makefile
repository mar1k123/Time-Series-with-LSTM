.PHONY: install test lint clean train predict notebook

install:
	pip install -r requirements.txt

test:
	pytest tests/ -v

lint:
	ruff check time_series_with_lstm/

train:
	python -m time_series_with_lstm.modeling.train

predict:
	python -m time_series_with_lstm.modeling.predict

notebook:
	jupyter lab

clean:
	rm -rf __pycache__/
	rm -rf time_series_with_lstm/__pycache__/
	rm -rf time_series_with_lstm/modeling/__pycache__/
	rm -rf tests/__pycache__/
	rm -rf .pytest_cache/
	rm -rf .ruff_cache/
	find . -name "*.pyc" -delete