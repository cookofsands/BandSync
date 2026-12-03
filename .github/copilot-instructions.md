# BandSync workspace instructions

- [x] Verify workspace instructions
- [x] Clarify project requirements
- [x] Scaffold Python/FastAPI and React/TypeScript project
- [x] Implement drum-referenced analysis MVP
- [x] Keep LLM reporting optional with deterministic fallback
- [x] Add tests, development tasks, and documentation
- [x] Validate Python dependencies, Ruff, pytest, and synthetic end-to-end analysis
- [x] Generate retry/delete/export/report-history flows and the project memory capsule
- [ ] Re-run Python and synthetic regression checks for the latest hardening changes
- [ ] Validate the frontend production build when an accessible npm registry is configured
- [ ] Validate timing conclusions with licensed or user-owned real synchronized multitrack audio
- [ ] Launch the complete development UI only when requested

## Product boundaries

- Treat drums as a dynamic internal timing reference, not an external source of musical truth.
- Analyze synchronized WAV stems exported from the same DAW timeline; drums and bass are required, rhythm guitar is optional.
- Do not infer wrong notes, musical intent, player ability, or responsibility.
- Always expose match count, coverage, confidence, and data-quality warnings with timing metrics.
- Keep source separation, mixed-phone-recording attribution, real-time analysis, pitch analysis, and release packaging out of the first version.
- Core analysis and deterministic reports must work without an LLM, API key, GPU, or network connection.
- If enabled, an LLM may only rewrite compact structured evidence and must fall back to the template report on failure.

## Engineering conventions

- Keep DSP code in `analysis/`, HTTP/application code in `backend/`, and UI code in `frontend/`.
- Keep thresholds centralized in `configs/analysis.json`; avoid magic timing constants in business logic.
- Preserve monotonic one-to-one event matching and reject events outside the configured matching window.
- Add deterministic tests for changes to matching, aggregation, metrics, reports, or configuration.
- Generated audio, analysis outputs, uploaded sessions, credentials, and external test media must not be committed.
