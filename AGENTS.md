# OpenPlanter: agent guide

An LLM investigation agent: it pulls public datasets, resolves entities across them, and writes findings into a markdown **wiki** that renders as a knowledge graph. The same agent exists twice:

- **Desktop app** (`openplanter-desktop/`): the product that ships. Release CI builds it (`.github/workflows/release.yml`). Rust core `crates/op-core`, Tauri IPC layer `crates/op-tauri`, TypeScript UI `frontend/`.
- **Python CLI** (`agent/`): standalone terminal agent (Rich REPL and Textual TUI). Still maintained, and the only one with recursive sub-agents.

Data pipelines live in `scripts/` (`fetch_*.py` per public source), Python tests in `tests/`, the baseline wiki in `wiki/`.

Path shorthand below: `op-core/` and `op-tauri/` mean `openplanter-desktop/crates/op-core/` and `openplanter-desktop/crates/op-tauri/`; `frontend/` means `openplanter-desktop/frontend/`.

## Where to change things

- **Engine step loop**: `op-core/src/engine/mod.rs` `solve`; background wiki curator in `engine/curator.rs`. Python: `agent/engine.py` `RLMEngine`.
- **LLM clients**: `op-core/src/model/anthropic.rs` and `model/openai.rs` (OpenAI-compatible: openai, openrouter, cerebras, ollama). Python: `agent/model.py`.
- **Tool dispatch**: `op-core/src/tools/mod.rs` `execute`; schemas in `tools/defs.rs`.
- **Tauri commands**: `op-tauri/src/commands/*.rs` (new file → add `pub mod` in `commands/mod.rs`), registered in `tauri::generate_handler!` in `op-tauri/src/main.rs`; frontend wrappers in `frontend/src/api/invoke.ts`.
- **Agent events** (`StepEvent`, `DeltaEvent`, …): defined in `op-core/src/events.rs`, built in `engine/mod.rs`, logged and forwarded by `op-tauri/src/bridge.rs`, typed in `frontend/src/api/types.ts`, consumed in `frontend/src/main.ts`, `components/ChatPane.ts`, `components/GraphPane.ts`.
- **New provider**: Rust `config.rs`, `builder.rs`, `credentials.rs`, `settings.rs`, `model/openai.rs` if OpenAI-compatible, `op-tauri/src/commands/config.rs`, `op-tauri/src/state.rs`; frontend `commands/model.ts`, `commands/completionRegistry.ts`, `components/App.ts`, `api/types.ts`; Python `agent/config.py`, `builder.py`, `credentials.py`, `settings.py`, `model.py`, `__main__.py`.

## Diagrams

Before changing how a request flows, the engine loop, the graph or sessions, open the matching diagram in `diagrams/`. Each `.html` cites file:line for every box. Rebuild a diagram from its `.json` spec with the seecode skill after changing what it shows.

| Question | Diagram |
|---|---|
| What are the parts and how do they talk? | `1-system-map` |
| What happens from prompt to answer? | `2-solve-sequence` |
| When does the step loop call tools, stop or fail? | `3-engine-loop` |
| Which op-core module depends on which? | `4-op-core-modules` |
| How does wiki markdown become graph nodes/edges? | `5-wiki-graph-model` |
| How is a session created, run, resumed, deleted? | `6-session-lifecycle` |
| Where does a folder or file belong? | `7-codebase-structure` |

## Verify

Run the suite for every language you touched. CI (`.github/workflows/ci.yml`) runs the same commands on every PR and push to `main`, plus Playwright e2e on Chromium; keep all three green.

```bash
# Python: needs 3.10+ (system python3 may be 3.9); python -m puts repo root on sys.path for scripts/
SKIP_LIVE_TESTS=1 uv run --python 3.12 --extra textual --extra dev python -m pytest -q --ignore=tests/test_integration_live.py
# Rust (op-core + op-tauri)
cd openplanter-desktop && cargo test --workspace
# Frontend unit tests + typecheck
cd openplanter-desktop/frontend && npm ci && npm test && npx tsc --noEmit
```

- Tests that hit a public API must carry the `SKIP_LIVE_TESTS` skip guard (see `tests/test_fetch_census_acs.py`); CI sets it, so an unguarded one breaks CI.
- `list_files` / `search_files` (Python and Rust) use ripgrep when it is on PATH and a directory walk otherwise. CI runners have no `rg`, so CI exercises the walk path your machine may skip; keep both honouring `glob`.
- `tests/test_integration_live.py` spends real API credits; it skips when keys are absent.
- User-facing desktop changes also need a run of the real app: `cargo install tauri-cli --version "^2"` once, then `cargo tauri dev` from `openplanter-desktop/`. Frontend e2e: `npm run test:e2e` (Playwright starts Vite on :5173).

## Parallel implementations

Rust files below say they "mirror" a Python file. A behaviour change in one side usually belongs in the other; if you change only one, say so in the commit.

| Python | Rust / TS |
|---|---|
| `agent/config.py` `AgentConfig` | `op-core/src/config.rs` |
| `agent/prompts.py` | `op-core/src/prompts.rs` |
| `agent/builder.py` (provider detection) | `op-core/src/builder.rs` |
| `agent/credentials.py`, `settings.py` | `op-core/src/credentials.rs`, `settings.rs` |
| `agent/tool_defs.py` | `op-core/src/tools/defs.rs` |
| `agent/wiki_graph.py` | `op-core/src/wiki/` (unused port; the desktop graph uses its own richer parser, below) |
| `op-tauri/src/bridge.rs` `extract_key_arg` | `frontend/src/components/contentParser.ts` `KEY_ARGS` |

Event and graph payload types are defined once in `op-core/src/events.rs` and mirrored by hand in `frontend/src/api/types.ts`; change both together.

## Known gaps

- **Tool sets differ.** Rust has no `subtask`, `execute`, `list_artifacts`, `read_artifact`, `read_image`, `repo_map`, so the desktop engine has no recursion. `engine::system_prompt` (`op-core/src/engine/mod.rs`) therefore always leaves out `RECURSIVE_SECTION` and `ACCEPTANCE_CRITERIA_SECTION`, whatever `config.recursive` / `acceptance_criteria` say; the UI's "recursive" mode label reflects config only. Porting those tools means re-enabling both sections there; two tests guard this (`test_system_prompt_only_names_available_tools`, `test_solve_request_omits_python_only_tools`).
- **Unused Rust code.** `op-core/src/wiki/` (parser, `WikiWatcher`) and `engine/judge.rs` are not called by the app. The live graph parser is `op-tauri/src/commands/wiki.rs`; edit there.

## Runtime layout

- Runtime state lives in `<workspace>/.openplanter/` (gitignored): `sessions/<id>/` holds `metadata.json`, `replay.jsonl`, `artifacts/`.
- The graph reads `.openplanter/wiki/index.md` first, then falls back to the committed `wiki/index.md`. The Python CLI seeds `.openplanter/wiki/` from `wiki/` (`agent/runtime.py` `_seed_wiki`); the desktop app does not seed.
- The desktop graph refreshes after every `agent:step` and after the curator finishes, not from a file watcher.

## Commits

Conventional prefixes (`feat:`, `fix:`, `docs:`, `test:`), one line, imperative.
