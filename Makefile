RECS_CSV := data/raw/recs2024_public_v1.csv
RECS_URL := https://www.eia.gov/consumption/residential/data/2024/csv/recs2024_public_v1.csv
RECS_SHA256 := fcd377ca9c7903410799de4861d65f19f2162b05a6798f2de2f25239e12b40d3

.PHONY: data personas probe results test

data: $(RECS_CSV)
	echo "$(RECS_SHA256)  $(RECS_CSV)" | sha256sum --check -

$(RECS_CSV):
	mkdir -p $(dir $@)
	curl --fail --location --silent --show-error --output $@.part $(RECS_URL)
	mv $@.part $@

personas: data
	uv run python scripts/make_personas.py $(RECS_CSV)

probe:
	uv run python scripts/probe_context.py claude-haiku-5-5
	uv run python scripts/probe_context.py claude-sonnet-5-5

results:
	uv run python -m scripts.make_results

test:
	uv run pytest -q
