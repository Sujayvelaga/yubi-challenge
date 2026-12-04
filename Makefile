PY ?= python

.PHONY: run test bench audit docker clean

## One-command execution: generate corpus, audit, score, prove invariants.
run:
	$(PY) run.py demo

test:
	$(PY) -m unittest discover -s tests -t tests

bench:
	$(PY) run.py bench --calls 20000 --workers 1,2,4

audit:
	$(PY) run.py audit --events out/corpus/events.jsonl

docker:
	docker build -t yubi-voice-audit .
	docker run --rm yubi-voice-audit

clean:
	rm -rf out
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
