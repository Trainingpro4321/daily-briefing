# Daily Intelligence Briefing — core engine

Collects news on 7 topic groups, asks a free AI model for an expert French
analysis of each, and writes the results to `output/<date>/`.
(Telegram delivery and scheduling come later.)

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env        # then add your own development API keys
```

## Commands

```bash
.venv/bin/python -m briefing check-config     # validate config.toml
.venv/bin/python -m briefing sources          # (step 3) feed health report
.venv/bin/python -m briefing collect          # (steps 4–6) collect, rank, enrich → cache
.venv/bin/python -m briefing generate --only quantique   # (steps 8–10) AI from cache
.venv/bin/python -m briefing run              # everything end to end
.venv/bin/python -m pytest -q                 # tests
```

## Layout

| Path | Role |
|---|---|
| `config.toml` | The only file the owner edits: settings, models, feeds, briefings, prompts |
| `briefing/models.py` | Data shapes shared by all stations |
| `briefing/config.py` | Load + validate config, with readable French errors |
| `briefing/collect.py` → `render.py` | One module per pipeline station |
| `tests/` | Unit tests (no network) |
