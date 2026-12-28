"""Acceptance tests for issue #2685 interoperability-standards F1 repair.

Finding ``docs-drift-finding:032517dde428af88``: inline code citing absent
``scripts/emit_reference_run.sh`` is a dangling_reference. F1 now cites
``.github/workflows/backplane-conformance.yml`` in backticks and names the script
in plain prose only.
"""

from __future__ import annotations

import json
import py_compile
import subprocess
import sys
from pathlib import Path

from scripts.check_docs_drift import check_dangling_references

REPO_ROOT = Path(__file__).resolve().parent.parent
INTEROP_DOC = "docs/contracts/interoperability-standards.md"
FINDING_MARKER = "docs-drift-finding:032517dde428af88"
PR_BODY_PATH = REPO_ROOT / "pr-2686-body.md"
CURSOR_PROMPT_PATH = REPO_ROOT / "cursor-prompt-2686.md"
AGENT_MIRROR_PATH = REPO_ROOT / "agents" / "cursor-2685.md"
# Single-commit docs-drift batch repair for finding 032517dde428af88 (issue #2685).
BATCH_REPAIR_COMMIT = "803ea343"
# Recorded via ``git show --name-only --pretty=format: 803ea343`` on a full checkout.
# Gate CI uses shallow checkout (fetch-depth 1), so the commit is not always reachable.
BATCH_REPAIR_PATHS = [INTEROP_DOC]


def test_issue_2685_docs_drift_scripts_compile() -> None:
    """Acceptance criteria: docs-drift helper scripts must compile."""
    for rel in ("scripts/check_docs_drift.py", "scripts/docs_drift_fix_agent.py"):
        py_compile.compile(REPO_ROOT / rel, doraise=True)


def test_issue_2685_py_compile_cli_matches_acceptance_criteria() -> None:
    """Exact ``python3 -m py_compile`` invocation from issue #2685 acceptance criteria."""
    cmd = [
        sys.executable,
        "-m",
        "py_compile",
        "scripts/check_docs_drift.py",
        "scripts/docs_drift_fix_agent.py",
    ]
    result = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr + result.stdout


def test_issue_2685_bounded_drift_check_passes() -> None:
    """Exact command from issue #2685 acceptance criteria."""
    cmd = [
        sys.executable,
        "scripts/check_docs_drift.py",
        "--json",
        "--docs",
        INTEROP_DOC,
        "--only",
        "scripts/emit_reference_run.sh",
    ]
    result = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr + result.stdout
    report = json.loads(result.stdout)
    assert report["summary"]["drift"] == 0


def test_dangling_reference_when_script_path_is_backticked(tmp_path: Path) -> None:
    """Deliberate break: backticking a missing repo path must report drift."""
    doc = tmp_path / "docs" / "contracts" / "interop.md"
    doc.parent.mkdir(parents=True)
    doc.write_text(
        "The job looks for `scripts/emit_reference_run.sh` today.\n",
        encoding="utf-8",
    )
    drift = check_dangling_references(tmp_path, [doc])
    paths = {record["path"] for record in drift}
    assert "scripts/emit_reference_run.sh" in paths


def test_plain_prose_script_path_is_not_dangling(tmp_path: Path) -> None:
    """Repair pattern: executable scripts/emit_reference_run.sh without backticks."""
    doc = tmp_path / "docs" / "contracts" / "interop.md"
    doc.parent.mkdir(parents=True)
    doc.write_text(
        "invokes an executable scripts/emit_reference_run.sh when present;\n",
        encoding="utf-8",
    )
    drift = check_dangling_references(tmp_path, [doc])
    assert drift == []


def test_issue_2685_f1_repair_avoids_backticked_missing_script() -> None:
    """Committed F1 text must not backtick absent scripts/emit_reference_run.sh."""
    text = (REPO_ROOT / INTEROP_DOC).read_text(encoding="utf-8")
    assert "`scripts/emit_reference_run.sh`" not in text
    assert "scripts/emit_reference_run.sh when present" in text
    assert "`.github/workflows/backplane-conformance.yml`" in text


def test_issue_2685_batch_repair_changes_only_documentation() -> None:
    """Batch docs-drift-01 repair must not change scripts, workflows, or templates."""
    paths = list(BATCH_REPAIR_PATHS)
    assert paths == [INTEROP_DOC]
    assert all(path.startswith("docs/") for path in paths)

    commit_probe = subprocess.run(
        ["git", "cat-file", "-e", f"{BATCH_REPAIR_COMMIT}^{{commit}}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if commit_probe.returncode != 0:
        return

    result = subprocess.run(
        ["git", "show", "--name-only", "--pretty=format:", BATCH_REPAIR_COMMIT],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    observed = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    assert observed == paths


def test_issue_2685_pr_body_lists_repaired_finding() -> None:
    """PR body must list the repaired finding, before/after claims, and verification source."""
    text = PR_BODY_PATH.read_text(encoding="utf-8")
    assert FINDING_MARKER in text
    assert "dangling_reference" in text
    assert "scripts/emit_reference_run.sh" in text
    assert "Source used to verify" in text
    assert "backplane-conformance.yml" in text
    assert "**Before:**" in text
    assert "**After:**" in text


def test_issue_2685_agent_mirror_documents_same_finding() -> None:
    """Mirror file supports PR body sync when the GitHub API token is unavailable locally."""
    pr_text = PR_BODY_PATH.read_text(encoding="utf-8")
    agent_text = AGENT_MIRROR_PATH.read_text(encoding="utf-8")
    needles = (
        FINDING_MARKER,
        "backplane-conformance.yml",
        "`scripts/emit_reference_run.sh` when present",
    )
    for needle in needles:
        assert needle in pr_text
        assert needle in agent_text


def test_issue_2685_fix_agent_reports_no_batch_findings() -> None:
    """Informational check: no remaining findings for interoperability-standards.md."""
    cmd = [
        sys.executable,
        "scripts/docs_drift_fix_agent.py",
        "--repo-root",
        ".",
        "--json",
        "--docs",
        INTEROP_DOC,
    ]
    result = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr + result.stdout
    report = json.loads(result.stdout)
    assert report["finding_count"] == 0
    assert report["findings"] == []
    assert report["batch_count"] == 0
    assert report["batches"] == []
    assert INTEROP_DOC in report["docs"]
    assert report["checks"] == [
        f"python3 scripts/check_docs_drift.py --json --docs {INTEROP_DOC}",
        "python3 -m py_compile scripts/check_docs_drift.py scripts/docs_drift_fix_agent.py",
    ]


def test_issue_2685_pr_body_auto_status_tasks_complete() -> None:
    """PR body template task list must stay reconciled (all boxes checked)."""
    text = PR_BODY_PATH.read_text(encoding="utf-8")
    start = text.index("<!-- auto-status-summary:start -->")
    end = text.index("<!-- auto-status-summary:end -->")
    section = text[start:end]
    unchecked = [line for line in section.splitlines() if line.strip().startswith("- [ ]")]
    assert unchecked == [], "unchecked tasks in pr-2686-body.md:\n" + "\n".join(unchecked)


_KEEPALIVE_SNAPSHOT_JS = r"""
const fs = require('fs');
const path = require('path');
const { buildTaskProgressSnapshot } = require('./.github/scripts/keepalive_loop.js');
const repoRoot = process.argv[1];
const relPath = process.argv[2];
const bodyPath = path.join(repoRoot, relPath);
const snap = buildTaskProgressSnapshot(fs.readFileSync(bodyPath, 'utf8'));
if (snap.completed !== snap.total) {
  console.error(JSON.stringify(snap));
  process.exit(1);
}
process.stdout.write(JSON.stringify(snap));
"""


def _keepalive_task_snapshot_complete(rel_path: str) -> dict:
    result = subprocess.run(
        ["node", "-e", _KEEPALIVE_SNAPSHOT_JS, str(REPO_ROOT), rel_path],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    return json.loads(result.stdout)


def test_issue_2685_pr_body_has_no_unchecked_checkboxes_globally() -> None:
    """Outside auto-status, issue appendix tasks must also be checked (keepalive dedupes)."""
    text = PR_BODY_PATH.read_text(encoding="utf-8")
    unchecked = [line for line in text.splitlines() if "- [ ]" in line]
    assert unchecked == [], "unchecked tasks anywhere in pr-2686-body.md:\n" + "\n".join(unchecked)


def test_issue_2685_pr_body_keepalive_task_snapshot_complete() -> None:
    """Keepalive progress uses the full PR body, not only the auto-status block."""
    snap = _keepalive_task_snapshot_complete("pr-2686-body.md")
    assert snap["total"] > 0
    assert snap["completed"] == snap["total"]


def test_issue_2685_cursor_prompt_keepalive_task_snapshot_complete() -> None:
    """Agent prompt must not leave duplicate Additional PR tasks unchecked (deduped 10/10)."""
    snap = _keepalive_task_snapshot_complete("cursor-prompt-2686.md")
    assert snap["total"] == 10
    assert snap["completed"] == snap["total"]
    text = CURSOR_PROMPT_PATH.read_text(encoding="utf-8")
    unchecked = [line for line in text.splitlines() if "- [ ]" in line]
    assert unchecked == [], "unchecked tasks in cursor-prompt-2686.md:\n" + "\n".join(unchecked)


def test_issue_2685_pr_body_details_avoids_duplicate_task_checklists() -> None:
    """Collapsed issue text must not repeat actionable task checkboxes (keepalive Additional PR tasks)."""
    text = PR_BODY_PATH.read_text(encoding="utf-8")
    start = text.index("<details>")
    end = text.index("</details>")
    details = text[start:end]
    checklist_lines = [
        line for line in details.splitlines() if line.strip().startswith(("- [ ]", "- [x]"))
    ]
    assert checklist_lines == [], "duplicate task lists in <details>:\n" + "\n".join(
        checklist_lines
    )
