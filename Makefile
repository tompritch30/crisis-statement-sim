RECS_CSV := data/raw/recs2024_public_v1.csv
RECS_URL := https://www.eia.gov/consumption/residential/data/2024/csv/recs2024_public_v1.csv
RECS_SHA256 := fcd377ca9c7903410799de4861d65f19f2162b05a6798f2de2f25239e12b40d3
# GSS 2024 cross-section, Release 3a, NORC's public Stata download (no account).
GSS_ZIP := data/raw/gss2024_stata.zip
GSS_URL := https://gss.norc.org/content/dam/gss/get-the-data/documents/stata/2024_stata.zip
GSS_SHA256 := 107c11ce811c004207844bd2d23265ec32370e27b72d965c630fe849fc971b6f

.PHONY: data personas estimate results test

data: $(RECS_CSV) $(GSS_ZIP)
	echo "$(RECS_SHA256)  $(RECS_CSV)" | sha256sum --check -
	echo "$(GSS_SHA256)  $(GSS_ZIP)" | sha256sum --check -

$(RECS_CSV):
	mkdir -p $(dir $@)
	curl --fail --location --silent --show-error --output $@.part $(RECS_URL)
	mv $@.part $@

$(GSS_ZIP):
	mkdir -p $(dir $@)
	curl --fail --location --silent --show-error --output $@.part $(GSS_URL)
	mv $@.part $@

personas: data
	uv run python -m statement_sim personas $(RECS_CSV) $(GSS_ZIP)

estimate:
	uv run python -m statement_sim estimate

results:
	uv run python -m statement_sim report

test:
	uv run pytest -q
