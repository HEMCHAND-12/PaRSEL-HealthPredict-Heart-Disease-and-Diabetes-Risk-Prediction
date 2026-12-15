PYTHON ?= .venv/bin/python
QUEUE_ARGS ?=

.PHONY: all baseline experiments status test heart-split heart-paper heart-final paper-protocol
.PHONY: queue queue-list queue-status backup heart-extension heart-extension-status
.PHONY: heart-native-search heart-native-status

all: baseline experiments

baseline:
	$(PYTHON) -m scripts.baseline_parsel

experiments:
	mkdir -p results
	nohup sh -c '$(PYTHON) -m scripts.run_experiments --phase1-priority --split both --include-tuned' >> results/phase1.log 2>&1 & echo $$! > results/phase1.pid

status:
	$(PYTHON) -m scripts.status

test:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m pytest -q -p no:cacheprovider

heart-split:
	$(PYTHON) -m scripts.heart_track split

heart-paper:
	$(PYTHON) -m scripts.heart_track paper

heart-final:
	$(PYTHON) -m scripts.heart_track final

paper-protocol:
	$(PYTHON) -m scripts.paper_protocol_replication both

queue:
	$(PYTHON) -m scripts.run_queue --run $(QUEUE_ARGS)

queue-list:
	$(PYTHON) -m scripts.run_queue --list

queue-status:
	$(PYTHON) -m scripts.run_queue --status

backup:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m scripts.backup_project

heart-extension:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m scripts.heart_extension --run

heart-extension-status:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m scripts.heart_extension --status

heart-native-search:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m scripts.heart_extension --config configs/heart_native_search_v2.json --run

heart-native-status:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m scripts.heart_extension --config configs/heart_native_search_v2.json --status
