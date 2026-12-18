.PHONY: install install-all lint format test eval eval-live run web tf-fmt tf-validate

install:
	uv pip install -e ".[dev]"

install-all:
	uv pip install -e ".[dev,gcp,eval]"

lint:
	ruff check birthday_card_agent evals tests

format:
	ruff format birthday_card_agent evals tests

test:
	pytest

eval:
	python -m evals.run_static_eval --min-pass-rate 1.0

eval-live:
	adk eval birthday_card_agent evals/birthday_card.evalset.json --config_file_path=evals/test_config.json

run:
	python -m birthday_card_agent.runner --interactive

web:
	adk web .

tf-fmt:
	terraform -chdir=infra/terraform fmt -check -recursive

tf-validate:
	terraform -chdir=infra/terraform init -backend=false
	terraform -chdir=infra/terraform validate
