# Agent instructions

Only project rules, rejected alternatives, and workflow constraints that cannot be inferred from the codebase live here.

## Architectural decisions (do not reverse without approval)

- Keep `xhigh` thinking omitted; it is too token-heavy.
- Keep static video input for Pass 0 YouTube analysis and Pass 1 chunks instead of `MediaProcessing.AGENTIC` (commit `618d123` benchmark: 2.8x latency and 10.9x thought/output tokens for 2.5% fewer total tokens).
- Keep `generateContent` streaming instead of the Interactions API to avoid server-side interaction state.
- Leave sampling `temperature` unset on Gemini 4 requests.
- Keep inline media payloads instead of Files API uploads to avoid remote file lifecycle state and `--base-url` proxy incompatibilities.
- Do not use legacy `google-generativeai`.
- Keep bracketed visual graphics (`[...]`, echo captions, `[?????]`) intact instead of stripping them to lower reading speed.
- Keep culturally specific foods, customs, and relational terms instead of domesticating them.
- Keep speaker attribution grounded in explicit evidence; never identify a speaker from appearance or voice timbre alone.

## Code invariants

- Use ASCII for documentation, code, and comments unless existing content requires another character set.
- Keep comments rare and explain only non-obvious behavior.
- Do not change cache keys (`preflight-v1`, manifest SHA-256 prefix, audio patch cache identity) or add automatic cache revisions without approval.
- Do not change timing semantics casually.
- Do not remove failed-run artifacts that support resume.
- Build Gemini configs via `_build_content_config()` whenever automatic function calling is not required, and assert disabled AFC and sanitized wire schemas on real SDK requests in `tests/test_e2e_pipeline.py` rather than adding unit tests for config helpers.
- Keep `modules/` acyclic: `core` and `io` have no internal imports; `media` imports only `io`; `gemini` imports `core`, `io`, and `media`; `pipeline` orchestrates; `gemini_subs.py` stays CLI-only.

## Testing rules

- Keep the test suite compact (target 45 to 70 collected items).
- Default to end-to-end scenarios using real FFmpeg fixtures (`tests/conftest.py`) and `ScriptedGeminiClient` over `httpx2.MockTransport`.
- Never replace FFmpeg with fake runners, bypass `google.genai.Client`, or monkeypatch `modules.*` functions to isolate pipeline stages.
- Do not add source-text, AST, prompt-prose, exact FFmpeg argument-array, manifest JSON, or private-helper assertions.
- Test each contract once at its highest practical boundary; fold validation inputs by equivalence class, extend existing scenarios instead of adding single-assertion micro-tests, and parametrize all three codecs (`vp9`, `h264`, `hevc`) only for codec-specific probing and splitting.

## Validation matrix

Run only checks strictly relevant to the changed files; do not run code checks for documentation or instruction edits.

| Changed files | Required checks |
| --- | --- |
| Documentation or instructions only | Check Markdown manually. |
| `scripts/*.sh` | `shellcheck <changed-script>` |
| `modules/core.py` | `uv run pytest tests/test_audio_patch.py tests/test_text_contracts.py` |
| `modules/io.py` or `modules/media.py` | `uv run pytest tests/test_media_io.py` |
| `modules/gemini.py` or `modules/pipeline.py` | `uv run pytest tests/test_e2e_pipeline.py` |
| `gemini_subs.py` | `uv run pytest tests/test_cli.py` and `uv run python gemini_subs.py --help` |
| `scripts/benchmark.py` | `uv run pytest tests/test_e2e_pipeline.py -k benchmark` and `./scripts/benchmark.py --help` |
| `tests/` | `uv run pytest <changed-test-file>` (or `uv run pytest` for `tests/conftest.py` or `tests/support/`) |
| Python production or test files | `uv run ruff check <changed-file>`, `uv run ruff format --check <changed-file>`, and `uv run ty check` |

Run the full `uv run pytest` suite when requested or when changing cross-module contracts.
