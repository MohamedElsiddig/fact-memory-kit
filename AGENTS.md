# AGENTS.md — how another agent should use this repo

You are an agent with shell access. This file is your operating manual for
`fact-memory-kit`. Follow it instead of inventing a workflow.

## Rules for this repo

- Never edit the installed plugin by hand: `~/.hermes/plugins/factkit` is a copy.
  Change `integrations/hermes/factkit/` (or the module it vendors), then run
  `bash integrations/hermes/factkit/install.sh` and confirm with
  `install.sh --check` / `factkit plugin-status` (both must print MATCH).
- The `factkit` on `PATH` is a shim the installer writes, not something to hand-edit:
  `bash integrations/hermes/factkit/install.sh --bin` renders
  `integrations/hermes/factkit/factkit-shim` into `${FACTKIT_BIN_DIR:-$HOME/.local/bin}/factkit`
  (mode 755, repo path baked in, key read from the plugin config at run time) and
  `install.sh --check --bin` verifies it. It refuses to overwrite a file without
  the `# factkit-shim v1` marker.
- Never patch `~/.hermes/plugins/holographic`; provider updates overwrite it.
  All writes go through its `MemoryStore` API.
- Embedding calls are capped at 1.5s and guarded by a breaker. Do not raise the
  timeout to hide a slow endpoint; fix the endpoint or accept degraded recall.
- Conflict values are compared through `factkit.units`. Add a normalisation case
  there before widening any regex.
- LLM adjudication is proposals only. It never writes to the store.

## 0. Pick the mode

**Companion (default).** If the host already runs Hermes holographic memory,
`~/.hermes/memory_store.db` is the authoritative store. Do not create a second
database and do not edit the provider. Install the plugin and point factkit at
that file:

```bash
bash integrations/hermes/factkit/install.sh
hermes plugins enable factkit
export FACTKIT_DB=~/.hermes/memory_store.db
factkit embed
```

Maintenance then runs against the live store, and every write goes through the
provider's `MemoryStore` API (see section 8).

**Standalone.** Only when there is no existing store, or for a separate corpus:
use `factkit init` and the default `~/.factkit/facts.db`.

## 1. Install (one time)

```bash
git clone https://github.com/MohamedElsiddig/fact-memory-kit.git
cd fact-memory-kit
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/factkit init          # standalone mode only
```

Add `.venv/bin` to `PATH`, or call `.venv/bin/factkit` explicitly. The only
runtime dependency is the Python standard library (3.10+).

The CLI reads its settings from environment variables only, so if you want a bare
`factkit` that already points at the live store, install the shim instead of
exporting variables by hand:

```bash
bash integrations/hermes/factkit/install.sh --bin   # ${FACTKIT_BIN_DIR:-~/.local/bin}/factkit, mode 755
bash integrations/hermes/factkit/install.sh --check --bin   # verify it, OK or DRIFT
```

The shim sets `FACTKIT_DB`, the embedding endpoint/model and reads the API key
from the plugin `config.yaml`; caller environment and `--db` still win. Without
it, pass those settings on every call — which is what the cron jobs do.

Verify:

```bash
factkit doctor
```

`doctor` prints the database path, fact count, embedding endpoint/model, a health
probe and per-model embedding coverage. If the embedding probe fails, the kit
still works — every read path degrades to BM25.

## 2. Point it at an embedding server

Any OpenAI-compatible `/v1/embeddings` endpoint works. With the shim installed
(`install.sh --bin`) these three are already set for the live store, so this
section is for a checkout with no shim, or to override its defaults. For a local
server:

```bash
export FACTKIT_EMBED_BASE_URL=http://127.0.0.1:1234/v1
export FACTKIT_EMBED_MODEL=text-embedding-nomic-embed-text-v1.5
# only if your server requires a bearer token:
export FACTKIT_EMBED_API_KEY=...
```

Then index once and confirm the gate:

```bash
factkit embed           # backfill + golden gate
factkit report          # coverage, latency, backlog
```

## 3. Retrieval order — do not skip steps

For any question about the user's own machines, accounts, preferences or past
decisions:

1. `factkit search "<query>" -k 5 --json` — the fact store.
2. If empty or low confidence: the project wiki / knowledge base
   (OpenKnowledge MCP, or `~/wikis` markdown).
3. If still unanswered: live system commands (`ss`, `lsof`, `systemctl`, `df`).
4. Only then the public web.

Stored user facts outrank live readings: the user may have upgraded hardware or
moved a service, and their stored value is the intended one.

Use `factkit route "<query>"` when unsure which source applies. It returns
`route`, `confidence` and the next command to run.

```bash
factkit route "what are my laptop specs"
# {"route": "facts", "hint": "factkit search \"...\"", "confidence": 1.0}
```

## 4. Writing facts

Store a fact when *all* of these hold:

* it stays true beyond this conversation (spec, preference, decision, config);
* it is self-contained (resolve "it"/"that" to the real noun);
* it has a subject you can name and a value worth retrieving.

Never store: questions, greetings, one-off task state, secrets you were only
shown transiently, or anything the user asked you to forget.

```bash
factkit add "<one self-contained sentence>" -c user_pref -t style --trust 0.9
```

Prefer `factkit capture "<text>"` first when you are unsure. It returns
`{"save": true|false, "score": ..., "reasons": [...]}`.

`category` is one of `user_pref`, `project`, `tool`, `general`, or an entity kind
such as `entity`.

## 5. Changing facts — never overwrite silently

* Update: `factkit update <id> --content "..." --reason "why"`.
* Supersede: add the new fact, then check `factkit conflicts scan` — the golden
  rule nominates the pair and you accept it in `factkit review`.
* Delete only on an explicit user request, with `--reason`.

Every mutation writes an audit row; you can always answer "who changed this and
when" with `factkit audit --fact-id <id> --json`.

## 6. Maintenance loop (weekly or after a batch of changes)

Companion mode (the live Hermes store):

```bash
DB=~/.hermes/memory_store.db

factkit holo conflicts --db $DB   # same subject, same attribute, different value
factkit holo stale     --db $DB   # aged facts and rotted ports/IPs/versions
factkit holo dupes     --db $DB   # near-identical text; numbers must match

factkit holo maintain  --db $DB   # classify + record proposals (no writes)
factkit holo maintain  --db $DB --auto                     # auto class in the plan
factkit holo maintain  --db $DB --auto --apply --limit 5 \
        --smoke examples/smoke_cases.json                  # apply behind the gate

factkit holo tombstones --db $DB                       # what a batch retired
factkit holo undo       --db $DB --fact-id 17 --apply  # restore it under a new id
factkit holo purge      --db $DB --days 90             # no dry run

factkit holo guard      --db $DB --text "<candidate>"  # verdict before a write; exit 1 blocks
factkit holo approve    --db $DB                       # pending proposals with 4-char codes
factkit holo approve    --db $DB --code 1a2b --apply   # accept (tombstone path)
factkit holo approve    --db $DB --code 1a2b --reject  # status only, facts untouched

factkit holo decay      --db $DB                       # age bands, read-only
factkit holo provenance --db $DB [--apply]             # hash diff vs provider writes
factkit holo prose      --db $DB --apply --llm-url https://llm.internal/v1 --llm-model <id>
factkit holo metrics    --db $DB --smoke <cases.json>  # hit@k + MRR, exit 1 when the gate fails
factkit holo limits     --db $DB [--apply]             # prune tombstones/audit, vacuum
factkit holo asof       --db $DB --text "<query>" --as-of 2026-03-01

factkit holo expand     --db $DB --text "<query>"          # alias expansion + capped rerank
factkit holo migrate    --db $DB [--verify] [--apply]      # second model, additive
factkit holo relations  --db $DB [--src N --dst M --rel R --apply]
factkit holo hops       --db $DB --text "<query>" --depth 2
factkit holo hrr        --db $DB --smoke <cases.json>      # A/B; exit 1 unless it wins both (currently loses, do not wire)
factkit holo rerank     --db $DB --text "<query>" --llm-url https://llm.internal/v1 --llm-model <id>
factkit holo ns         --db $DB [--namespace X --assign-id N] [--text "<query>"]
```

Standalone mode (the factkit corpus):

```bash
factkit conflicts scan     # stale contradictions
factkit ttl scan           # aged facts and rotted ports/IPs/versions
factkit bridge <file|state.db>  # optional: propose facts from a transcript or Hermes DB
factkit review             # human decides
factkit gate               # retrieval is still healthy
factkit report             # numbers, not impressions
```

Rules:

* Report-only by default. `--apply` acts on exactly the report it is attached to.
* `maintain` applies only the policy's auto class: near-duplicates ≥ 0.98, or a
  `port`/`ip`/`version` conflict on a shared declared entity with a ≥ 7-day gap
  and no trust downgrade. Hard limits: 5 per run, abort above 20% of the store,
  revert the batch when the smoke gate regresses. Every retirement is
  tombstoned first, so it is undoable.
* `--auto` is a policy switch, not consent. Do not enable it unless the user asks.
* `holo guard` is the only pre-write check; `ok` means "no named attribute
  conflicts", not "novel". Run it before bulk inserts.
* Approvals: accept requires `--apply` (otherwise it is a dry run). Codes are
  stable across listings; never re-derive a pair by hand.
* `holo limits --apply` never archives facts; archiving is an explicit module
  call that exports and verifies JSONL first. Vacuum needs free disk >= 2x DB.
* `asof` post-filters `prefetch`: the provider search is not time-aware, so say
  so when reporting historical answers.
* Backups: `~/.hermes/scripts/factkit_backup.py` daily at 02:40, restore drill
  Sundays at 05:00 (`factkit_drill.sh`). Both silent on success.
* None of `expand`, `hops`, `hrr`, `rerank` or `ns` belong in the per-turn hook.
  `hops` costs extra reads; `rerank` measured ~2.3 s for five hits and must keep
  returning `no_gain` rather than reordering; `hrr` lost on live corpus (hit@5
  0.56 vs 0.76, MRR 0.52 vs 0.77), verdict: do not wire.
* `holo migrate --apply` is additive (`INSERT OR IGNORE`), resumable, and never
  touches another model's rows. `--rollback` needs the literal confirm token and
  refuses to delete the last model.
* `relations.infer` and `ns` listing are proposals/read-only; `link` is the only
  write and it is explicit.
* The vendored-file list lives in `integrations/hermes/factkit/manifest.txt` and
  is read by both `install.sh` and `factkit plugin-status`. Add a module there,
  not to parallel arrays; `--check` must print `OK` before any version bump.
* Hooks must never create the store: a missing database disables recall (one
  warning) rather than creating an empty one. Handles are cached per path and
  closed on session end; dedupe is session-keyed.
* `rerank` is off by default. Embedding mode is wired at a 250 ms deadline and
  timed out 25/25 on the live corpus, so enabling it changes nothing; `llm` mode
  costs ~2.3 s. Do not turn it on without new A/B numbers.
* Smoke-case ids in `examples/smoke_cases.json` are placeholders; replace them
  with ids from the store being guarded or the gate checks nothing.
* `bridge` requires an LLM endpoint and is opt-in; proposals are deduped.
* Run `gate` after any change to retrieval or embeddings. A failed gate is a
  blocker: report the metric that dropped, do not call it "better".

## 7. Machine-readable use

Every read command accepts `--json` (search, list, audit, conflicts, ttl,
proposals, review queue, report). Example:

```bash
factkit search "transcriber port" -k 3 --json
```

```json
[{"fact_id": 94, "content": "Transcriber listens on 8010", "score": 0.0328,
  "bm25_rank": 1, "vec_rank": 2, "vec_score": 0.71, "entities": ["Whisper"]}]
```

Prefer these fields over parsing human output.

## 8. Bulk operations

```bash
factkit export --out facts.json --with-embeddings
factkit import facts.json --dry-run
factkit import facts.json
factkit import --hermes ~/.hermes/memory_store.db   # from a Hermes agent
```

Import skips duplicates, validates trust scores, and never overwrites. Use
`--validate-golden golden.json` to confirm every referenced fact survived.

## 9. Failure modes

| Symptom | Meaning | Action |
|---|---|---|
| `embedding service unreachable` | endpoint down or wrong URL | facts unchanged; fix env, rerun `factkit embed` |
| `coverage` below 100% | new facts added while the service was down | rerun `factkit embed` |
| gate fails after adding facts | golden set is stale or retrieval regressed | `factkit gate -v`, then `golden-write` if the corpus changed |
| `database is locked` | two writers | retry; WAL is on, keep writes short |
| dashboard returns 401 | token configured, request has none | send `Authorization: Bearer <token>` or open `/?token=...` |
| dashboard shows nothing | server started against another `FACTKIT_DB` | check `factkit doctor` |
| `table facts has no column named source` | `factkit add` against a companion Hermes store: the provider's schema has no `source` column | add through `fact_store` (the provider API) or `MemoryStore.add_fact_status`, not `factkit add` |
| user chat fragments appear as facts | holographic `auto_extract` is on and its regex stores raw sentences at trust −0.1 | set `plugins.hermes-memory-store.auto_extract false`, then delete the low-trust batch |
| `gate` fails right after facts were deleted/reseeded | `golden.json` still points at ids from the old corpus | `factkit golden-write`, then `gate` again |
| orphan `fact_embeddings` rows | the provider's `remove_fact` relies on `ON DELETE CASCADE`, but `foreign_keys` is off by default | `DELETE FROM fact_embeddings WHERE fact_id NOT IN (SELECT fact_id FROM facts)` |
| `factkit doctor` shows `~/.factkit/facts.db` and a refused `127.0.0.1:1234` embedder | no shim on `PATH`, so the CLI fell back to the standalone defaults | `bash integrations/hermes/factkit/install.sh --bin`, then re-run `doctor` (expect `~/.hermes/memory_store.db`) |
| `install.sh --bin` refuses to overwrite `factkit` | a foreign binary or hand-written shim sits at the target and lacks the `# factkit-shim v1` marker | remove or rename that file deliberately, then re-run `--bin`; the installer will not clobber it for you |

## 10. What not to do

* Do not edit `memory_store.db` or the SQLite file directly; use the CLI/API so
  the audit trail and FTS triggers stay consistent.
* Do not delete facts to resolve a contradiction without review.
* Do not claim retrieval improved without quoting `r_at_5`, `mrr` and `fp`.
* Do not commit a `golden.json` generated from a demo database into a real
  deployment — generate it against the corpus you are shipping.
