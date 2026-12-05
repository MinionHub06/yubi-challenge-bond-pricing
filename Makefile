IMAGE := yubi-bond-engine

.PHONY: run build test bench local-test local-run

run: build            ## one command: build (runs tests) + end-to-end demo
	docker run --rm $(IMAGE)

build:
	docker build -t $(IMAGE) .

test: build
	docker run --rm --entrypoint python $(IMAGE) -m pytest -p no:cacheprovider

bench: build
	docker run --rm $(IMAGE) bench --n 100000

local-test:           ## without Docker (Python 3.12): pip install -r requirements.in first
	PYTHONPATH=src python -m pytest

local-run:
	PYTHONPATH=src python -m bondengine demo
