.PHONY: run install build evaluate significance clean

run: install build evaluate significance

install:
	pip install -r requirements.txt --break-system-packages

build:
	python build_corpus.py

evaluate:
	python evaluate.py

significance:
	python significance.py

clean:
	rm -f data/corpus.jsonl results/results.json
