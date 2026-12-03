# VaaniGuard. `make run` is the one command: build the image, run the end-to-end demo.
IMAGE  ?= vaaniguard:local
PYTHON ?= python3
VENV   := .venv
BIN    := $(VENV)/bin
# Write outputs to ./out as the calling user (avoids root-owned files on Linux hosts).
USERFLAG := --user $(shell id -u 2>/dev/null || echo 1000):$(shell id -g 2>/dev/null || echo 1000)
MOUNT    := -v "$(CURDIR)/out:/app/out"

.PHONY: help run build test lint audit-sample bench setup run-local test-local clean

help:
	@echo "make run           build image + simulate/audit 20k calls + write out/report.html"
	@echo "make test          full invariant/property test suite inside the image"
	@echo "make audit-sample  audit the transcripts in data/sample/"
	@echo "make bench         100k-call throughput run (no report)"
	@echo "make lint          lint the policy pack"
	@echo "make run-local     same as 'make run' without Docker (venv from the hashed lockfile)"

run: build
	@mkdir -p out
	docker run --rm $(USERFLAG) $(MOUNT) $(IMAGE)

build:
	docker build -t $(IMAGE) .

test: build
	docker run --rm --entrypoint python $(IMAGE) -m pytest

lint: build
	docker run --rm $(IMAGE) lint

audit-sample: build
	@mkdir -p out
	docker run --rm $(USERFLAG) $(MOUNT) $(IMAGE) audit data/sample --out /app/out/audit

bench: build
	@mkdir -p out
	docker run --rm $(USERFLAG) $(MOUNT) $(IMAGE) demo --calls 100000 --no-report --out /app/out/bench

setup: $(BIN)/python
$(BIN)/python: requirements.lock
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --require-hashes --no-deps -r requirements.lock
	@touch $(BIN)/python

run-local: setup
	PYTHONPATH=src PYTHONHASHSEED=0 $(BIN)/python -m vaaniguard demo --out out

test-local: setup
	PYTHONPATH=src $(BIN)/python -m pytest

clean:
	rm -rf out .pytest_cache .hypothesis
