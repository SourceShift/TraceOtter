.PHONY: doctor test distill-smoke smoke

doctor:
	python -m traceotter.cli --json doctor

test:
	python -m compileall traceotter
	python -m pytest -q

# Smoke runs use the sanitized synthetic fixtures so they work for any
# contributor with no private data. Point --jsonl/--codex at your own history
# (e.g. $HOME/.codex/sessions) to run against real trajectories.
smoke:
	python -m traceotter.cli --json pipeline \
		--jsonl examples/fixtures \
		--out /tmp/traceotter-smoke \
		--limit-files 10 \
		--max-events-per-file 2000

distill-smoke:
	python -m traceotter.cli --json distill \
		--jsonl examples/fixtures \
		--out /tmp/traceotter-distill-smoke \
		--limit-files 10 \
		--max-events-per-file 2000
