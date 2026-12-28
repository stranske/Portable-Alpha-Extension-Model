### Keepalive: OFF
<!-- meta:issue:2685 -->

### Source Issue #2685: [Docs Drift] Repair docs/contracts/interoperability-standards.md

Base: main
Head: cursor/issue-2685

Source: https://github.com/stranske/Portable-Alpha-Extension-Model/issues/2685

## Repaired findings

### `docs-drift-finding:032517dde428af88` — `dangling_reference` → `scripts/emit_reference_run.sh`

| Field | Value |
| --- | --- |
| **Doc** | `docs/contracts/interoperability-standards.md` (Part F, **F1. Reference run**) |
| **Kind** | deterministic / `dangling_reference` |
| **Source used to verify** | Repository tree; `.github/workflows/backplane-conformance.yml` |

**Before:** The synced conformance job looks for `` `scripts/emit_reference_run.sh` `` today; that name stays valid as a one-line wrapper for CI.

**After:** The synced conformance job (``.github/workflows/backplane-conformance.yml``) invokes an executable `scripts/emit_reference_run.sh` when present; that conventional name stays valid as a one-line wrapper for CI.

Commit `803ea343` ties this edit to the listed finding only (F1 paragraph).

**Regression tests:** `pytest tests/test_check_docs_drift_issue_2685.py -m "not slow" -q` (bounded acceptance CLI, `py_compile` on docs-drift scripts, fix-agent `finding_count: 0`, batch commit `803ea343` touches only `docs/contracts/interoperability-standards.md`; deliberate break restores drift when the script path is backticked).

**Informational fix-agent plan (this round):** `finding_count: 0`, `findings: []`, `batches: []` for `docs/contracts/interoperability-standards.md` only.

<!-- auto-status-summary:start -->
## Automated Status Summary
#### Scope
The docs-drift fix-agent found source-of-truth documentation claims that no longer match current repository state in `stranske/Portable-Alpha-Extension-Model`. Stale operational docs mislead agents and humans during workflow maintenance.

#### Tasks
- [x] Update `docs/contracts/interoperability-standards.md` so its cited claims match the current tree.
- [x] Tie every edit in `docs/contracts/interoperability-standards.md` to one listed finding and preserve unrelated wording.
- [x] Include the relevant before/after claim in the pull request body.
- [x] Run `scripts/check_docs_drift.py` and the compile check exactly as the Acceptance Criteria give them.
- [x] Rerun `scripts/docs_drift_fix_agent.py` without `--apply` and read its plan as informational context.
- [x] `python3 scripts/check_docs_drift.py --json --docs docs/contracts/interoperability-standards.md --only scripts/emit_reference_run.sh` passes after the repair.
- [x] `python3 -m py_compile scripts/check_docs_drift.py scripts/docs_drift_fix_agent.py` passes after the repair.
- [x] The pull request changes only documentation files for this batch.
- [x] The PR body lists each repaired finding and the source used to verify it.
- [x] `python3 scripts/docs_drift_fix_agent.py --repo-root . --json --docs docs/contracts/interoperability-standards.md` was reviewed for remaining non-batch findings.

#### Acceptance criteria
- [x] `python3 scripts/check_docs_drift.py --json --docs docs/contracts/interoperability-standards.md --only scripts/emit_reference_run.sh` passes after the repair.
- [x] `python3 -m py_compile scripts/check_docs_drift.py scripts/docs_drift_fix_agent.py` passes after the repair.

- [x] The pull request changes only documentation files for this batch.
- [x] The PR body lists each repaired finding and the source used to verify it.

<!-- auto-status-summary:end -->

<details>

<summary>Full Issue Text</summary>



## Why
The docs-drift fix-agent found source-of-truth documentation claims that no longer match current repository state in `stranske/Portable-Alpha-Extension-Model`. Stale operational docs mislead agents and humans during workflow maintenance.

## Scope
Repair only the docs named in this issue for batch `docs-drift-01`:

- `docs/contracts/interoperability-standards.md`: dangling_reference (dangling_reference); target `scripts/emit_reference_run.sh`; Referenced in docs/contracts/interoperability-standards.md; source=scripts/emit_reference_run.sh

## Non-Goals
- Do not change workflow YAML, scripts, templates, generated artifacts, or consumer repositories.
- Do not broaden the docs or rewrite unrelated sections.
- Do not resolve findings outside this batch.

## Tasks
- [x] Update `docs/contracts/interoperability-standards.md` so its cited claims match the current tree.
- [x] Tie every edit in `docs/contracts/interoperability-standards.md` to one listed finding and preserve unrelated wording.
- [x] Include the relevant before/after claim in the pull request body.
- [x] Run `scripts/check_docs_drift.py` and the compile check exactly as the Acceptance Criteria give them.
- [x] Rerun `scripts/docs_drift_fix_agent.py` without `--apply` and read its plan as informational context.

## Acceptance Criteria
- [x] `python3 scripts/check_docs_drift.py --json --docs docs/contracts/interoperability-standards.md --only scripts/emit_reference_run.sh` passes after the repair.
- [x] `python3 -m py_compile scripts/check_docs_drift.py scripts/docs_drift_fix_agent.py` passes after the repair.

- [x] The pull request changes only documentation files for this batch.
- [x] The PR body lists each repaired finding and the source used to verify it.

## Informational Checks
These commands may still report findings for other batches and should not block this batch once the required checks pass:

- [x] `python3 scripts/docs_drift_fix_agent.py --repo-root . --json --docs docs/contracts/interoperability-standards.md` was reviewed for remaining non-batch findings.

## Implementation Notes
Use `scripts/docs_drift_fix_agent.py` output for the repair prompt and plan. Evidence trace:

- `docs/contracts/interoperability-standards.md` -> `scripts/emit_reference_run.sh` (deterministic/dangling_reference)

<!-- docs-drift-finding:032517dde428af88 -->



</details>

—
PR created automatically to engage Cursor.

<!-- pr-preamble:start -->
<!-- meta:issue:2685 -->
> **Source:** Issue #2685

Closes #2685

<!-- pr-preamble:end -->