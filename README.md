# Post-Conversation Analysis System

A Django REST API that automatically analyzes customer support conversations
across seven NLP metrics — sentiment, empathy, clarity, relevance, accuracy,
completeness, and response time — with Celery orchestrating scheduled
background analysis and a Django admin dashboard for reviewing results.

## Features

- **Upload conversations** — POST a user/AI message sequence; all content is stored.
- **Seven analysis metrics** — every conversation is scored on clarity,
  relevance, accuracy, completeness, empathy, sentiment, and average response
  time, plus fallback detection, resolution status, and escalation flags.
- **On-demand and scheduled analysis** — trigger analysis through the API, or
  let Celery Beat process pending conversations every minute.
- **Reports API** — list and filter analyses by sentiment, resolution,
  escalation and overall-score band, or by analysis-date window, ordered by overall score, plus a
  summary rollup, a per-day trends rollup, and a CSV export over the
  filtered set.
- **Admin dashboard** — manage conversations, messages, and analyses from
  Django admin.

## Stack

- **Backend:** Django 4.2, Django REST Framework
- **NLP:** TextBlob, NLTK (spaCy optional — the analyzer degrades gracefully)
- **Task queue:** Celery + django-celery-beat (Redis broker)
- **Database:** SQLite by default (swap to PostgreSQL via `DATABASES`)

## Project layout

```
analysis/                  Django app
  analyzers.py             Metric computation (pure functions, no DB access)
  models.py                Conversation, Message, ConversationAnalysis
  serializers.py           API serializers (`message` field maps to Message.text)
  views.py                 Conversation / analyse / reports endpoints
  tasks.py                 Celery tasks (single + scheduled batch analysis)
  tests.py                 78-test suite: analyzer, API, filters, summary, trends, export, tasks
conversation_analyzer/     Django project (settings, celery app)
sample_data/               Example payload accepted verbatim by the API
```

## Quick start

```bash
git clone https://github.com/Prajit-22/post-conversation-analysis.git
cd post-conversation-analysis
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python manage.py migrate
python manage.py runserver
```

Optional, for scheduled background analysis (requires Redis):

```bash
celery -A conversation_analyzer worker -l info      # terminal 2
celery -A conversation_analyzer beat -l info        # terminal 3
```

## API usage

Create a conversation (the file in `sample_data/` works as-is):

```bash
curl -X POST http://localhost:8000/api/conversations/ \
  -H 'Content-Type: application/json' \
  -d @sample_data/sample_conversation.json
```

Trigger analysis:

```bash
curl -X POST http://localhost:8000/api/analyse/ \
  -H 'Content-Type: application/json' \
  -d '{"conversation_id": 1}'
```

Browse reports (filterable by `sentiment` and `resolution`):

```bash
curl 'http://localhost:8000/api/reports/?sentiment=negative&ordering=-overall_score'
```

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/conversations/` | GET, POST | List/create conversations with nested messages (at least one message required) |
| `/api/analyse/` | POST | Run analysis for a `conversation_id` (idempotent); 400 if it has no messages |
| `/api/reports/` | GET | Paginated, filterable analysis results |
| `/api/reports/summary/` | GET | Aggregate rollup (totals, resolution rate, escalations, overall and per-metric averages, sentiment breakdown, score-distribution bands) over the filtered set |
| `/api/reports/export/` | GET | CSV download of the filtered set (every matching row, no pagination) |
| `/admin/` | — | Admin dashboard |

## Configuration

Environment variables (all optional for local development):

| Variable | Default | Purpose |
|---|---|---|
| `SECRET_KEY` | built-in dev key | Override in production |
| `CELERY_BROKER_URL` | `redis://localhost:6379/0` | Celery broker |
| `CELERY_RESULT_BACKEND` | `redis://localhost:6379/0` | Celery result backend |

## Running the tests

```bash
python manage.py test
```

The suite covers the analyzer contract (score ranges, key completeness),
metric behavior (positive, fallback-loop, and timestamped conversations),
edge cases (mixed timestamp formats, question detection, curly apostrophes in phrase matching),
every API endpoint, and both Celery tasks. Tests run without Redis or a
spaCy model installed.

## Notes

- The analyzer is rule-based and deterministic — no external model downloads
  are required. If `en_core_web_sm` is installed it can be plugged in without
  changing the public API.
- `avg_response_time` is computed from optional ISO-8601 `timestamp` fields
  on each message; without them it falls back to a demo default (5 seconds).
  Timestamps without a UTC offset are read as UTC, so naive and offset-aware
  values can appear in the same conversation. The import API accepts a
  `timestamp` per message and stores it (messages without one are stamped at
  save time), and both the analyse endpoint and the Celery task pass stored
  timestamps to the analyzer, so response times reflect the real conversation.
- A user turn counts as a question if it contains `?` or a whole question word
  (`how`, `what`, `why`, `when`, `where`, `which`, `can you`, `could you`);
  words that merely contain one, like "show", do not.
- `GET /api/reports/` filters: `sentiment`, `resolution` and `escalation_needed`.
  Boolean filters accept `true`/`false`, `1`/`0` or `yes`/`no` (any case);
  anything else returns 400. Numeric `min_score`/`max_score` bound the
  `overall_score` (0..1, boundaries inclusive); a non-numeric,
  out-of-range or inverted band returns 400. `analyzed_after`/
  `analyzed_before` bound the analysis timestamp: an ISO date
  (`2026-11-25`) or datetime (`2026-11-25T14:30:00Z`); a bare date covers
  that whole UTC day, naive datetimes are read as UTC, both ends are
  inclusive, and an unparsable value or inverted window returns 400.
  Results can be ordered with `?ordering=`
  (`overall_score`, `created_at`); the default is highest score first.
  `GET /api/reports/summary/` applies the same filters and returns
  `total_analyses`, `resolved`, `resolution_rate`, `escalations`,
  `average_overall_score`, `average_response_time`,
  `average_fallback_count`, an `average_scores` object with the mean of each
  metric (clarity, relevance, accuracy, completeness, empathy, sentiment)
  over the same filtered set, a zero-filled `by_sentiment` breakdown, and a
  `score_distribution` object counting the same rows in fixed overall-score
  bands (`0-0.25`, `0.25-0.5`, `0.5-0.75`, `0.75-1`; bands are
  lower-inclusive and upper-exclusive, with the top band closed so a perfect
  1.0 counts); rate and averages are null when no analyses match, and the
  distribution is zero-filled.
  `GET /api/reports/trends/` applies the same filters and returns a
  per-day rollup over the trailing `days` window (default 30, allowed
  1-365; anything else returns 400): `days`, the `since` cutoff date, and
  a `daily` list with one entry per UTC calendar day that has at least one
  analysis, each carrying `date`, `analyses`, `average_overall_score`,
  `resolved` and `resolution_rate`; days with no analyses are omitted.
  `GET /api/reports/export/` applies the same filters and ordering but
  ignores pagination, streaming every matching row as a CSV attachment
  (`reports.csv`) with conversation id/title, all metric scores, sentiment,
  response time, resolution/escalation flags, fallback count, and analysis
  timestamp; scores are rounded to three decimals (response time to two).
  Invalid filter values return 400 here too.
