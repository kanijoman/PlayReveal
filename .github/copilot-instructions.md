# PlayReveal — Copilot Workspace Instructions

These instructions apply to every Copilot session in this repository.

---

## Project Stack

- **Backend**: Python 3.11, FastAPI, SQLAlchemy + SQLite, pytest
- **Frontend**: Vite 5, React 18, TypeScript, Tailwind v3, TanStack Query v5, vitest
- **Runtime environment**: always use `.venv\Scripts\python.exe` (isolated venv). Never use the global system Python.
- **Backend dev server**: `.venv\Scripts\python.exe -m uvicorn playreveal.api.main:app --reload --port 8000`
- **i18n**: `useLang()` / `useT()` + `translations.ts` with `es` / `en` sections — every user-facing string must have both keys.

---

## TDD Workflow for Bug Fixes

When correcting any bug, **always follow this order**:

1. **Write the failing test first** (red phase)
   - Add a new test class to `tests/unit/test_calibration_regression.py` or an appropriate existing test file.
   - The test must import the function/endpoint under test and assert the correct behaviour.
   - Run the test and confirm it **fails** before writing any fix.

2. **Implement the fix** (green phase)
   - Change only the code necessary to make the test pass.
   - Do not refactor or add features beyond what the failing test requires.

3. **Verify** (full suite)
   - Run `.venv\Scripts\python.exe -m pytest tests/ -q --no-cov` — all tests must pass.
   - Run `npm run build` in `frontend/` — must compile without errors.

4. **Document the bug in the test**
   - Each regression test class must include a docstring block that describes:
     - What the bug was (symptom)
     - What the fix was
   - Use the existing `TestCollinearPointsReturn422` class as the style reference.

> Skipping the red phase (writing the fix before the test) is not acceptable.

---

## Design Principles

These principles are **mandatory** on all new code and must be applied when modifying existing code.

### SOLID
- **S — Single Responsibility**: every module, class, and function has exactly one reason to change. Router functions orchestrate; domain classes compute; DB models persist. Do not mix these concerns.
- **O — Open/Closed**: extend behaviour through composition or configuration, not by editing existing conditionals. Add new detection backends or exporters without touching existing ones.
- **L — Liskov Substitution**: subtypes must be drop-in replacements for their base types. `RoboflowPlayerDetector` must be usable wherever `PlayerDetector` is expected.
- **I — Interface Segregation**: keep protocol/abstract-base boundaries narrow. A caller that only needs `detect()` must not be forced to depend on tracking or export methods.
- **D — Dependency Inversion**: high-level modules depend on abstractions, not concrete implementations. Inject `PlayerDetector | RoboflowPlayerDetector` through config/factory; never instantiate them deep inside business logic.

### DRY (Don't Repeat Yourself)
- Every piece of knowledge lives in **one** place. Helper functions (`_parse_hsv`, `_kmeans_numpy`) must not be duplicated across modules.
- Shared logic must be extracted to `playreveal/utils/` or the nearest common ancestor module before a second call-site appears.
- DB schema migrations (ALTER TABLE) must be applied in a single location (`session.py:init_db`), not scattered across routers.

### Library-First
- **Always prefer established third-party libraries over writing from scratch.** If a library already solves the problem (e.g. `scikit-learn` for clustering, `httpx` for HTTP, `pydantic` for validation), use it.
- Before implementing a utility function, search PyPI / npm for a maintained package. Document the choice in a comment if a library was deliberately rejected (e.g. ABI mismatch).
- Pure-numpy/pure-JS fallbacks are only acceptable as emergency fallbacks when the preferred library is unavailable at runtime — and must be clearly labelled as such.

---

## Code Quality

### Python
- **Line length**: 100 characters maximum (`tool.ruff` → `line-length = 100`).
- **Cyclomatic complexity**: ≤ 10 per function (`mccabe.max-complexity = 10`). Split functions that exceed this.
- **Linting**: ruff with rules `E, W, F, C, N, I, UP`. Run `ruff check .` before committing.
- **Type checking**: mypy strict mode. New public functions must be fully annotated. Run `mypy playreveal/`.
- **Coverage**: minimum 80 % (`--cov-fail-under=80`). New code must include tests that keep coverage above this threshold.
- **Naming**: snake_case for modules/functions/variables, PascalCase for classes, UPPER_SNAKE for module-level constants.
- **Private helpers**: prefix with `_` (e.g. `_parse_hsv`, `_sample_jersey_colors`). Keep side-effect-free helpers pure so they are easy to test in isolation.

### TypeScript / React
- **No `any`**: avoid TypeScript `any`; define proper interfaces in `src/api/types.ts` mirroring the Pydantic schemas.
- **Component size**: prefer components under 150 lines. Extract sub-components or custom hooks when a component grows beyond that.
- **Async mutation pattern**: every `useMutation` must have an `onError` handler that stores the message in local state and renders it near the triggering element.
- **No inline styles** except for dynamic values (e.g. computed HSV colour swatches). Use Tailwind classes for everything static.

---

## Code Conventions

### Backend
- Regression tests live in `tests/unit/test_calibration_regression.py` unless a more specific test file exists.
- The `api_client` fixture in `conftest.py` uses an **isolated per-test SQLite DB** (in `tmp_path`). Tests must never write to `playreveal.db`.
- Raw DB column values (e.g. `dominant_color_hsv` stored as JSON string) must be parsed with a helper (`_parse_hsv()`) before passing to Pydantic schemas.
- Avoid top-level imports of `cv2`, `sklearn`, or `numpy` in router modules — use lazy imports inside functions to prevent ABI issues at module-load time.
- FastAPI endpoints must be **synchronous** (`def`, not `async def`) unless they genuinely `await` something. Background tasks that need to return data synchronously must complete in-request, not via `BackgroundTasks`.
- HTTP error responses must always include a human-readable `detail` string. Never let an unhandled Python exception produce a 500 — catch at the boundary and raise `HTTPException`.

### Frontend
- All user-visible strings must use `useT()` — no hardcoded English or Spanish literals in JSX.
- When adding a new key to `translations.ts`, add it to **both** `es` and `en` sections in the same commit.
- Components that trigger async mutations must expose an `onError` handler that sets visible error state.
- The Axios client (`src/api/client.ts`) has a response interceptor that extracts FastAPI's `detail` field. Error messages from `useMutation` `onError` callbacks are therefore already human-readable — display them directly.
- UI actions that may produce stale data (e.g. re-running extraction) must always reset prior state (assignments, errors) before re-calling the mutation.

### i18n Rules
- The translation object type is inferred from the `es` section. The `en` section must contain **exactly the same keys** in the same order.
- Key naming convention: camelCase, descriptive noun+verb or noun+adjective (e.g. `extractColors`, `reExtractColors`, `assignPlaceholder`).
- Never use raw enum/constant strings (e.g. `TEAM_A`) as display labels — always map through a translated label object.

---

## Running Tests

```powershell
# Backend (from project root)
.venv\Scripts\python.exe -m pytest tests/ -q --no-cov

# Frontend
cd frontend ; npm test -- --run

# Linting + type-check (backend)
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m mypy playreveal/
```
