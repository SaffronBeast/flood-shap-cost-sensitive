.PHONY: install reproduce tables figures paper test verify clean

install:
	pip install -r requirements.txt

reproduce:
	bash scripts/reproduce_all.sh

tables:
	python code/10_consolidate_results.py

figures:
	python code/11_generate_figures.py

paper:
	cd paper && pdflatex -interaction=nonstopmode paper.tex && bibtex paper && pdflatex -interaction=nonstopmode paper.tex && pdflatex -interaction=nonstopmode paper.tex

test:
	pytest tests/ -v

verify:
	python scripts/verify_claims.py

clean:
	rm -rf __pycache__ .pytest_cache code/__pycache__ tests/__pycache__
