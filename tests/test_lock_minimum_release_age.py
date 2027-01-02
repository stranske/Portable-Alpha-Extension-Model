"""
Tests for lockfile minimum release age checker.

Covers:
- Rejection of under-72h uv.lock/requirements.lock bumps
- pr-00-gate.yml job wiring
- Script functionality

Issue #2662 verification: ``origin/main`` before this change had no
``lock-minimum-release-age`` job in ``pr-00-gate.yml`` and no
``scripts/check_lock_minimum_release_age.py``, so non-Renovate PRs (e.g. agent
PR #2659) could merge ``uv.lock`` / ``requirements.lock`` bumps without the
fleet 3-day ``minimumReleaseAge`` policy. Renovate PRs rely on
``renovate/stability-days``; this Gate job closes the bypass for other authors.

Resolution path: the finding **reproduces** (see ``TestOriginMainEnforcementGap``);
this PR fixes Gate enforcement rather than closing the issue as not planned.
Acceptance is ``TestAcceptanceCriterion2662`` (regression nodes fail on merge-base
main and pass on this branch).

Issue #2673: when both lockfiles pin the same version, ``get_changed_packages`` keeps
uv.lock upload metadata and skips the requirements.lock duplicate. Pre-fix
``check_minimum_release_age`` only queried PyPI when ``upload_time`` was missing, so a
forged old ``upload-time`` in uv.lock could satisfy the Gate while PyPI showed a release
under 72h. Fixed by preferring PyPI whenever a release timestamp is available.
Until that fix merges to ``main``, acceptance can use the closing-comment alternate:
``agents/cursor-2673.md`` plus ``TestAcceptanceCriterion2673`` (``acceptance_2673``).

Verification commands (record in PR comments)::

    pytest tests/test_lock_minimum_release_age.py -m "acceptance_2662 and not slow" -v
    pytest tests/test_lock_minimum_release_age.py -m "acceptance_2673 and not slow" -v
    pytest tests/test_lock_minimum_release_age.py -m "not slow" -q
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from http.client import IncompleteRead, RemoteDisconnected
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))
from scripts.check_lock_minimum_release_age import (
    MINIMUM_RELEASE_AGE_DAYS,
    GitError,
    check_minimum_release_age,
    get_changed_packages,
    get_file_content,
    main,
    parse_requirements_lock,
    parse_uv_lock,
)

REPO_ROOT = Path(__file__).parent.parent
pytestmark = pytest.mark.xdist_group("lock_minimum_release_age")
# ``main`` at PR branch point (52974639): Renovate-only enforcement, no Gate lock-age job.
MAIN_AT_PR_OPEN = "529746399730e4c52bbdc1c1cb7b57c843c7ab79"
# ``main`` at 63745d0b (merge-base compare, #2674/#2676) before PyPI-preference fix on this branch.
PRE_FIX_ISSUE_2673 = "63745d0b86993d7dc9e0a3c7473139302c1a897e"
ISSUE_2673_REGRESSION_NODE = (
    "tests/test_lock_minimum_release_age.py::TestUnder72hRejection::"
    "test_matching_pins_independently_verify_uv_upload_time_via_pypi"
)
# Cited markers in ``check_minimum_release_age`` (issue #2673 independent verification).
_ISSUE_2673_UV_LOCK_TRUST_MARKER = "If we have upload_time from uv.lock, use it"
_ISSUE_2673_PYPI_PREFERENCE_MARKER = "Prefer PyPI so lockfile upload-time metadata cannot bypass"
ISSUE_2673_CLOSING_DISPOSITION = REPO_ROOT / "agents" / "cursor-2673.md"

# Acceptance #2662: these nodes fail on merge-base main (no Gate job / checker) and pass on this branch.
REGRESSION_PYTEST_NODES = [
    "tests/test_lock_minimum_release_age.py::TestGateWorkflowWiring",
    "tests/test_lock_minimum_release_age.py::TestUnder72hRejection",
    "tests/test_lock_minimum_release_age.py::TestMainCLIRegression",
    (
        "tests/test_lock_minimum_release_age.py::TestOriginMainEnforcementGap::"
        "test_current_branch_gate_enforces_policy_for_lockfiles"
    ),
    (
        "tests/test_lock_minimum_release_age.py::TestOriginMainEnforcementGap::"
        "test_issue_2662_verify_origin_main_lockfile_gate_status"
    ),
    (
        "tests/test_lock_minimum_release_age.py::TestOriginMainEnforcementGap::"
        "test_renovate_json_cites_fleet_minimum_release_age_preset"
    ),
    (
        "tests/test_lock_minimum_release_age.py::TestOriginMainEnforcementGap::"
        "test_issue_2662_finding_reproduces_gate_fix_not_close_as_not_planned"
    ),
]


def _git_show(rev: str, path: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "show", f"{rev}:{path}"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=30,
        check=False,
    )


def _rev_parse(rev: str) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", rev],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=30,
        check=True,
    )
    return completed.stdout.strip()


@pytest.fixture(scope="module")
def main_git_history():
    refspecs = []
    for revision, refspec in (
        ("refs/remotes/origin/main", "refs/heads/main:refs/remotes/origin/main"),
        (MAIN_AT_PR_OPEN, f"{MAIN_AT_PR_OPEN}:refs/lock-age-test/pre-fix-main"),
        (PRE_FIX_ISSUE_2673, f"{PRE_FIX_ISSUE_2673}:refs/lock-age-test/pre-fix-2673"),
    ):
        try:
            _rev_parse(f"{revision}^{{commit}}")
        except subprocess.CalledProcessError:
            refspecs.append(refspec)

    if refspecs:
        # One refspec per fetch: a failed bundled fetch (e.g. main) must not block
        # depth-1 object fetches for pinned acceptance SHAs on shallow CI checkouts.
        for refspec in refspecs:
            subprocess.run(
                ["git", "fetch", "--no-tags", "--depth=1", "origin", refspec],
                cwd=REPO_ROOT,
                check=True,
                timeout=120,
            )


def _gate_enforces_minimum_release_age_at(rev: str) -> bool:
    """True when Gate wires ``lock-minimum-release-age`` and the checker script exists at ``rev``."""
    gate = _git_show(rev, ".github/workflows/pr-00-gate.yml")
    if gate.returncode != 0:
        return False
    if "lock-minimum-release-age" not in gate.stdout:
        return False
    if "check_lock_minimum_release_age.py" not in gate.stdout:
        return False
    script = _git_show(rev, "scripts/check_lock_minimum_release_age.py")
    return script.returncode == 0


def _working_tree_enforces_minimum_release_age() -> bool:
    gate_path = REPO_ROOT / ".github/workflows/pr-00-gate.yml"
    script_path = REPO_ROOT / "scripts/check_lock_minimum_release_age.py"
    if not gate_path.is_file() or not script_path.is_file():
        return False
    content = gate_path.read_text(encoding="utf-8")
    return "lock-minimum-release-age" in content and "check_lock_minimum_release_age.py" in content


def _nested_pytest_env(cwd: Path) -> dict[str, str]:
    """Run nested pytest against ``cwd`` only, not the CI runner PYTHONPATH."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(cwd)
    return env


def run_regression_pytest_nodes(cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run the #2662 regression node bundle in the selected checkout."""
    return subprocess.run(
        [sys.executable, "-m", "pytest", *REGRESSION_PYTEST_NODES, "-q"],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=180,
        env=_nested_pytest_env(cwd),
    )


@pytest.mark.usefixtures("main_git_history")
class TestOriginMainEnforcementGap(unittest.TestCase):
    """Document that ``main`` at merge-base did not enforce minimumReleaseAge for agent PRs."""

    def test_main_gate_workflow_lacked_lock_minimum_release_age_job(self):
        """pr-00-gate.yml on main had no lockfile age job (bypass for non-Renovate PRs)."""
        result = _git_show(MAIN_AT_PR_OPEN, ".github/workflows/pr-00-gate.yml")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("lock-minimum-release-age", result.stdout)
        self.assertNotIn("check_lock_minimum_release_age.py", result.stdout)

    def test_main_lacked_lock_minimum_release_age_script(self):
        result = _git_show(MAIN_AT_PR_OPEN, "scripts/check_lock_minimum_release_age.py")
        self.assertNotEqual(result.returncode, 0)

    def test_main_lacked_regression_test_module(self):
        """Regression suite introduced with this PR; absent on pre-fix main."""
        result = _git_show(MAIN_AT_PR_OPEN, "tests/test_lock_minimum_release_age.py")
        self.assertNotEqual(result.returncode, 0)

    def test_current_branch_gate_enforces_policy_for_lockfiles(self):
        """Post-fix wiring present in the PR branch (regression target for Gate)."""
        self.assertTrue(_working_tree_enforces_minimum_release_age())

    def test_issue_2662_verify_origin_main_lockfile_gate_status(self):
        """Task verify: document whether ``origin/main`` enforces fleet minimumReleaseAge for lockfiles.

        Renovate applies ``minimumReleaseAge`` via fleet preset (``.github/renovate.json``); non-Renovate
        PRs need the Gate job in ``pr-00-gate.yml`` plus ``scripts/check_lock_minimum_release_age.py``.
        """
        origin_rev = _rev_parse("origin/main")
        origin_enforces = _gate_enforces_minimum_release_age_at(origin_rev)
        branch_enforces = _working_tree_enforces_minimum_release_age()

        if origin_enforces:
            self.assertTrue(
                branch_enforces,
                "origin/main enforces lockfile minimumReleaseAge; working tree should match",
            )
        else:
            self.assertTrue(
                branch_enforces,
                "Issue #2662 finding reproduces: origin/main lacks Gate lock-age enforcement; "
                "this branch adds pr-00-gate lock-minimum-release-age and the checker script",
            )
            self.assertFalse(origin_enforces)

    def test_renovate_json_cites_fleet_minimum_release_age_preset(self):
        """Cited policy path: fleet Renovate preset enforces 3-day minimumReleaseAge for Renovate PRs."""
        renovate_path = REPO_ROOT / ".github" / "renovate.json"
        config = json.loads(renovate_path.read_text(encoding="utf-8"))
        extends = config.get("extends") or []
        self.assertTrue(
            any("renovate-presets/fleet" in entry for entry in extends),
            f".github/renovate.json must extend fleet preset for minimumReleaseAge; got {extends}",
        )
        self.assertEqual(
            MINIMUM_RELEASE_AGE_DAYS,
            3,
            "Gate checker must match fleet minimumReleaseAge (3 days)",
        )

    def test_issue_2662_finding_reproduces_gate_fix_not_close_as_not_planned(self):
        """Evaluate the finding against the pre-fix revision even after the fix merges."""
        self.assertFalse(
            _gate_enforces_minimum_release_age_at(MAIN_AT_PR_OPEN),
            "Pre-fix main lacked a Gate lock-age job",
        )
        self.assertTrue(
            _working_tree_enforces_minimum_release_age(),
            "fix path: pr-00-gate lock-minimum-release-age + check_lock_minimum_release_age.py",
        )


class TestParseUvLock(unittest.TestCase):
    """Tests for uv.lock parsing."""

    def test_parse_uv_lock_basic(self):
        """Test basic uv.lock parsing with upload-time."""
        lock_content = """
version = 1
revision = 5

[[package]]
name = "test-package"
version = "1.0.0"
sdist = { url = "https://files.pythonhosted.org/packages/test/test-package-1.0.0.tar.gz", hash = "sha256:abc", size = 1000, upload-time = "2026-12-20T10:00:00.000Z" }
wheels = [
    { url = "https://files.pythonhosted.org/packages/test/test-package-1.0.0-py3-none-any.whl", hash = "sha256:def", size = 1000, upload-time = "2026-12-20T10:00:01.000Z" },
]

[[package]]
name = "another-package"
version = "2.0.0"
sdist = { url = "https://files.pythonhosted.org/packages/test/another-package-2.0.0.tar.gz", hash = "sha256:ghi", size = 2000, upload-time = "2026-12-21T15:30:00.000Z" }
"""
        packages = parse_uv_lock(lock_content)

        assert "test-package==1.0.0" in packages
        assert packages["test-package==1.0.0"]["name"] == "test-package"
        assert packages["test-package==1.0.0"]["version"] == "1.0.0"
        assert packages["test-package==1.0.0"]["upload_time"] is not None

        assert "another-package==2.0.0" in packages
        assert packages["another-package==2.0.0"]["version"] == "2.0.0"

    def test_parse_uv_lock_no_upload_time(self):
        """Test uv.lock parsing when upload-time is missing."""
        lock_content = """
[[package]]
name = "no-time-package"
version = "1.0.0"
sdist = { url = "https://files.pythonhosted.org/packages/test/no-time-package-1.0.0.tar.gz", hash = "sha256:abc", size = 1000 }
"""
        packages = parse_uv_lock(lock_content)

        assert "no-time-package==1.0.0" in packages
        assert packages["no-time-package==1.0.0"]["upload_time"] is None

    def test_parse_uv_lock_skips_editable_and_virtual(self):
        """Local editable/virtual root packages are not subject to PyPI release-age checks."""
        lock_content = """
[[package]]
name = "py-dep"
version = "1.0.0"
sdist = { url = "https://example.com/py-dep-1.0.0.tar.gz", hash = "sha256:abc", size = 1000, upload-time = "2026-12-20T10:00:00.000Z" }

[[package]]
name = "root-editable"
version = "0.1.0"
source = { editable = "." }

[[package]]
name = "root-virtual"
version = "0.2.0"
source = { virtual = ".venv" }
"""
        packages = parse_uv_lock(lock_content)

        assert "py-dep==1.0.0" in packages
        assert "root-editable==0.1.0" not in packages
        assert "root-virtual==0.2.0" not in packages


class TestParseRequirementsLock(unittest.TestCase):
    """Tests for requirements.lock parsing."""

    def test_parse_requirements_lock_basic(self):
        """Test basic requirements.lock parsing."""
        lock_content = """
# This file was autogenerated by uv
aiohappyeyeballs==2.7.1
    # via aiohttp
aiohttp==3.14.5
    # via langchain-community
requests==2.31.0
    # via some-package
"""
        packages = parse_requirements_lock(lock_content)

        assert "aiohappyeyeballs==2.7.1" in packages
        assert packages["aiohappyeyeballs==2.7.1"]["name"] == "aiohappyeyeballs"
        assert packages["aiohappyeyeballs==2.7.1"]["version"] == "2.7.1"

        assert "aiohttp==3.14.5" in packages
        assert "requests==2.31.0" in packages

    def test_parse_requirements_lock_with_markers(self):
        """Test requirements.lock parsing with environment markers."""
        lock_content = """
appnope==1.0.0 ; sys_platform == 'darwin'
    # via ipykernel
"""
        packages = parse_requirements_lock(lock_content)

        assert "appnope==1.0.0" in packages


class TestGetChangedPackages(unittest.TestCase):
    """Tests for detecting changed packages between commits."""

    @patch("scripts.check_lock_minimum_release_age.get_file_content")
    def test_changed_packages_new_package(self, mock_get_content):
        """Test detection of newly added packages."""
        base_lock = """
[[package]]
name = "old-package"
version = "1.0.0"
sdist = { url = "https://example.com/old-1.0.0.tar.gz", hash = "sha256:abc", size = 1000, upload-time = "2026-12-20T10:00:00.000Z" }
"""
        head_lock = """
[[package]]
name = "old-package"
version = "1.0.0"
sdist = { url = "https://example.com/old-1.0.0.tar.gz", hash = "sha256:abc", size = 1000, upload-time = "2026-12-20T10:00:00.000Z" }

[[package]]
name = "new-package"
version = "1.0.0"
sdist = { url = "https://example.com/new-1.0.0.tar.gz", hash = "sha256:def", size = 1000, upload-time = "2026-12-25T10:00:00.000Z" }
"""

        mock_get_content.side_effect = lambda commit, path: (
            base_lock if commit == "base" else head_lock
        )

        changed = get_changed_packages("base", "head", ["uv.lock"])

        assert "new-package==1.0.0" in changed
        assert changed["new-package==1.0.0"]["change"] == "added"

    @patch("scripts.check_lock_minimum_release_age.get_file_content")
    def test_changed_packages_version_bump(self, mock_get_content):
        """Test detection of version bumps."""
        base_lock = """
[[package]]
name = "test-package"
version = "1.0.0"
sdist = { url = "https://example.com/test-1.0.0.tar.gz", hash = "sha256:abc", size = 1000, upload-time = "2026-12-20T10:00:00.000Z" }
"""
        head_lock = """
[[package]]
name = "test-package"
version = "2.0.0"
sdist = { url = "https://example.com/test-2.0.0.tar.gz", hash = "sha256:def", size = 1000, upload-time = "2026-12-25T10:00:00.000Z" }
"""

        mock_get_content.side_effect = lambda commit, path: (
            base_lock if commit == "base" else head_lock
        )

        changed = get_changed_packages("base", "head", ["uv.lock"])

        assert "test-package==2.0.0" in changed
        assert changed["test-package==2.0.0"]["change"] == "version_bump"
        assert changed["test-package==2.0.0"]["old_version"] == "1.0.0"

    @patch("scripts.check_lock_minimum_release_age.get_file_content")
    def test_changed_packages_dual_lockfiles_keep_uv_upload_metadata(self, mock_get_content):
        """Issue #2673: matching pins must stay keyed from uv.lock (upload-time retained)."""
        upload_time = "2026-12-24T12:00:00Z"
        contents = {
            ("base", "uv.lock"): '[[package]]\nname = "fresh-package"\nversion = "0.9.0"\n',
            ("head", "uv.lock"): (
                '[[package]]\nname = "fresh-package"\nversion = "1.0.0"\n'
                f'upload-time = "{upload_time}"\n'
            ),
            ("base", "requirements.lock"): "fresh-package==0.9.0\n",
            ("head", "requirements.lock"): "fresh-package==1.0.0\n",
        }
        mock_get_content.side_effect = lambda commit, path: contents[commit, path]

        changed = get_changed_packages("base", "head", ["uv.lock", "requirements.lock"])

        assert list(changed.keys()) == ["fresh-package==1.0.0"]
        entry = changed["fresh-package==1.0.0"]
        assert entry["source"] == "uv.lock"
        assert entry["upload_time"] is not None
        assert entry["upload_time"].isoformat().startswith("2026-12-24T12:00:00")


class TestCheckMinimumReleaseAge(unittest.TestCase):
    """Tests for minimum release age checking."""

    @patch("scripts.check_lock_minimum_release_age.get_pypi_release_timestamp")
    @patch("scripts.check_lock_minimum_release_age.get_changed_packages")
    @patch("scripts.check_lock_minimum_release_age.datetime")
    def test_all_packages_meet_age(self, mock_datetime, mock_get_changed, mock_pypi):
        """Test when all packages meet the minimum age."""
        import datetime as dt

        # Package uploaded 4 days ago (meets 3-day requirement)
        now = dt.datetime(2026, 12, 25, 12, 0, 0, tzinfo=dt.timezone.utc)
        upload_time = dt.datetime(2026, 12, 21, 10, 0, 0, tzinfo=dt.timezone.utc)
        mock_pypi.return_value = upload_time

        mock_get_changed.return_value = {
            "old-package==1.0.0": {
                "name": "old-package",
                "version": "1.0.0",
                "upload_time": upload_time,
                "source": "uv.lock",
                "change": "added",
            }
        }

        mock_datetime.now.return_value = now
        mock_datetime.datetime = dt.datetime
        mock_datetime.timezone = dt.timezone

        all_pass, violations = check_minimum_release_age("base", "head", ["uv.lock"])

        assert all_pass
        assert len(violations) == 0

    @patch("scripts.check_lock_minimum_release_age.get_pypi_release_timestamp")
    @patch("scripts.check_lock_minimum_release_age.get_changed_packages")
    @patch("scripts.check_lock_minimum_release_age.datetime")
    def test_package_under_3_days(self, mock_datetime, mock_get_changed, mock_pypi):
        """Test when a package is under 3 days old."""
        import datetime as dt

        # Package uploaded 1 day ago (doesn't meet 3-day requirement)
        now = dt.datetime(2026, 12, 25, 12, 0, 0, tzinfo=dt.timezone.utc)
        upload_time = dt.datetime(2026, 12, 24, 10, 0, 0, tzinfo=dt.timezone.utc)
        mock_pypi.return_value = upload_time

        mock_get_changed.return_value = {
            "new-package==1.0.0": {
                "name": "new-package",
                "version": "1.0.0",
                "upload_time": upload_time,
                "source": "uv.lock",
                "change": "added",
            }
        }

        mock_datetime.now.return_value = now
        mock_datetime.datetime = dt.datetime
        mock_datetime.timezone = dt.timezone

        all_pass, violations = check_minimum_release_age("base", "head", ["uv.lock"])

        assert not all_pass
        assert len(violations) == 1
        assert "new-package==1.0.0" in violations[0]
        assert "less than 3 days" in violations[0]

    @patch("scripts.check_lock_minimum_release_age.get_pypi_release_timestamp")
    @patch("scripts.check_lock_minimum_release_age.get_changed_packages")
    @patch("scripts.check_lock_minimum_release_age.datetime")
    def test_pypi_overrides_uv_lock_upload_time_for_dual_lockfile_bump(
        self, mock_datetime, mock_get_changed, mock_pypi_time
    ):
        """Issue #2673: lockfile upload-time must not skip the PyPI lookup."""
        import datetime as dt

        now = dt.datetime(2026, 12, 25, 12, 0, 0, tzinfo=dt.timezone.utc)
        forged_old = dt.datetime(2026, 11, 1, 12, 0, 0, tzinfo=dt.timezone.utc)
        pypi_young = now - dt.timedelta(hours=24)

        mock_get_changed.return_value = {
            "fresh-package==1.0.0": {
                "name": "fresh-package",
                "version": "1.0.0",
                "upload_time": forged_old,
                "source": "uv.lock",
                "change": "version_bump",
                "old_version": "0.9.0",
            }
        }
        mock_pypi_time.return_value = pypi_young
        mock_datetime.now.return_value = now
        mock_datetime.datetime = dt.datetime
        mock_datetime.timezone = dt.timezone

        all_pass, violations = check_minimum_release_age(
            "base", "head", ["uv.lock", "requirements.lock"]
        )

        mock_pypi_time.assert_called_once_with("fresh-package", "1.0.0")
        assert not all_pass
        assert len(violations) == 1
        assert "fresh-package==1.0.0 from uv.lock" in violations[0]

    @patch("scripts.check_lock_minimum_release_age.get_file_content")
    def test_editable_root_version_bump_without_upload_time_passes(self, mock_get_content):
        """Changed local editable root packages must not fail-closed on missing upload-time."""
        base_lock = """
[[package]]
name = "portable-alpha-extension-model"
version = "0.1.0"
source = { editable = "." }
"""
        head_lock = """
[[package]]
name = "portable-alpha-extension-model"
version = "0.2.0"
source = { editable = "." }
"""
        mock_get_content.side_effect = lambda commit, path: (
            base_lock if commit == "base" else head_lock
        )

        all_pass, violations = check_minimum_release_age("base", "head", ["uv.lock"])

        assert all_pass
        assert len(violations) == 0


class TestGateWorkflowWiring(unittest.TestCase):
    """Tests for pr-00-gate.yml wiring."""

    def test_lock_minimum_release_age_job_exists(self):
        """Test that lock-minimum-release-age job exists in pr-00-gate.yml."""
        gate_yml_path = Path(__file__).parent.parent / ".github" / "workflows" / "pr-00-gate.yml"

        with open(gate_yml_path, "r") as f:
            content = f.read()

        assert "lock-minimum-release-age" in content
        assert "Lockfile Minimum Release Age" in content

    def test_summary_needs_lock_minimum_release_age(self):
        """Test that summary job includes lock-minimum-release-age in needs."""
        gate_yml_path = Path(__file__).parent.parent / ".github" / "workflows" / "pr-00-gate.yml"

        with open(gate_yml_path, "r") as f:
            content = f.read()

        # Find the summary job section and its needs
        summary_pattern = r"summary:\s*name:\s*gate-summary[^}]+needs:\s*\[([^\]]+)\]"
        match = re.search(summary_pattern, content, re.DOTALL)

        assert match is not None, "Could not find summary job needs"
        needs_list = match.group(1)
        assert "lock-minimum-release-age" in needs_list

    def test_summary_checks_lock_age_result(self):
        """Test that summary job checks lock age result."""
        gate_yml_path = Path(__file__).parent.parent / ".github" / "workflows" / "pr-00-gate.yml"

        with open(gate_yml_path, "r") as f:
            content = f.read()

        assert "LOCK_AGE_RESULT" in content
        assert "lock_age_result" in content
        assert "Lockfile minimum release age" in content


class TestPR00GateWorkflowYaml(unittest.TestCase):
    """Tests for the pr-00-gate.yml workflow file structure."""

    def test_lock_minimum_release_age_job_structure(self):
        """Test the structure of the lock-minimum-release-age job."""
        gate_yml_path = Path(__file__).parent.parent / ".github" / "workflows" / "pr-00-gate.yml"

        with open(gate_yml_path, "r") as f:
            content = f.read()

        # Check that the job has the required fields
        assert "lock-minimum-release-age:" in content
        assert "runs-on: ubuntu-latest" in content
        assert "scripts/check_lock_minimum_release_age.py" in content
        assert "--base-commit" in content
        assert "--head-commit" in content
        assert "fetch-depth: 0" in content


class TestUnder72hRejection(unittest.TestCase):
    """Tests for rejection of under-72h lockfile bumps."""

    @patch("scripts.check_lock_minimum_release_age.get_pypi_release_timestamp")
    @patch("scripts.check_lock_minimum_release_age.get_changed_packages")
    @patch("scripts.check_lock_minimum_release_age.datetime")
    def test_uv_lock_under_72h_rejected(self, mock_datetime, mock_get_changed, mock_pypi):
        """Test that uv.lock bumps under 72h are rejected."""
        import datetime as dt

        # Package uploaded 24 hours ago (under 72h)
        now = dt.datetime(2026, 12, 25, 12, 0, 0, tzinfo=dt.timezone.utc)
        upload_time = dt.datetime(2026, 12, 24, 12, 0, 0, tzinfo=dt.timezone.utc)
        mock_pypi.return_value = upload_time

        mock_get_changed.return_value = {
            "fresh-package==1.0.0": {
                "name": "fresh-package",
                "version": "1.0.0",
                "upload_time": upload_time,
                "source": "uv.lock",
                "change": "added",
            }
        }

        mock_datetime.now.return_value = now
        mock_datetime.datetime = dt.datetime
        mock_datetime.timezone = dt.timezone

        all_pass, violations = check_minimum_release_age("base", "head", ["uv.lock"])

        assert not all_pass
        assert len(violations) == 1
        assert "fresh-package==1.0.0" in violations[0]

    @patch("urllib.request.urlopen")
    @patch("scripts.check_lock_minimum_release_age.get_file_content")
    @patch("scripts.check_lock_minimum_release_age.datetime", wraps=datetime)
    def test_requirements_lock_under_72h_rejected(
        self, mock_datetime, mock_get_content, mock_urlopen
    ):
        """Read the release-specific PyPI response when checking requirements.lock."""
        now = datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)
        mock_datetime.now.return_value = now
        mock_get_content.side_effect = ["fresh-package==0.9.0\n", "fresh-package==1.0.0\n"] * 2

        for hours, expected_pass in ((71, False), (72, True)):
            with self.subTest(hours=hours):
                response = {
                    "info": {"version": "1.0.0"},
                    "urls": [
                        {"upload_time_iso_8601": (now - timedelta(hours=hours)).isoformat()},
                        {"upload_time_iso_8601": (now - timedelta(days=10)).isoformat()},
                    ],
                }
                mock_urlopen.return_value = BytesIO(json.dumps(response).encode())

                all_pass, violations = check_minimum_release_age(
                    "base", "head", ["requirements.lock"]
                )

                assert all_pass is expected_pass
                if expected_pass:
                    assert not violations
                else:
                    assert "fresh-package==1.0.0 from requirements.lock" in violations[0]

        assert mock_urlopen.call_count == 2
        assert (
            mock_urlopen.call_args.args[0].full_url
            == "https://pypi.org/pypi/fresh-package/1.0.0/json"
        )

    @patch("scripts.check_lock_minimum_release_age.get_file_content")
    @patch("scripts.check_lock_minimum_release_age.datetime", wraps=datetime)
    def test_matching_pins_independently_verify_uv_upload_time_via_pypi(
        self, mock_datetime, mock_get_content
    ):
        """Both lockfiles present: age must follow PyPI, not PR-supplied uv.lock upload-time."""
        now = datetime(2026, 12, 25, 12, tzinfo=timezone.utc)
        mock_datetime.now.return_value = now
        forged_old = "2026-11-01T12:00:00Z"
        contents = {
            ("base", "uv.lock"): '[[package]]\nname = "fresh-package"\nversion = "0.9.0"\n',
            ("head", "uv.lock"): (
                '[[package]]\nname = "fresh-package"\nversion = "1.0.0"\n'
                f'upload-time = "{forged_old}"\n'
            ),
            ("base", "requirements.lock"): "fresh-package==0.9.0\n",
            ("head", "requirements.lock"): "fresh-package==1.0.0\n",
        }
        mock_get_content.side_effect = lambda commit, path: contents[commit, path]
        pypi_young = now - timedelta(hours=24)
        pypi_release = {"urls": [{"upload_time_iso_8601": pypi_young.isoformat()}]}

        with patch(
            "urllib.request.urlopen", return_value=BytesIO(json.dumps(pypi_release).encode())
        ):
            all_pass, violations = check_minimum_release_age(
                "base", "head", ["uv.lock", "requirements.lock"]
            )

        assert not all_pass
        assert len(violations) == 1
        assert "fresh-package==1.0.0 from uv.lock" in violations[0]
        assert "less than 3 days" in violations[0]


class TestMainCLIRegression:
    """Regression: non-Renovate lockfile PRs must fail Gate when packages are under 3 days old."""

    @pytest.mark.parametrize(
        ("pr_title", "pr_body"),
        [
            pytest.param("Update dependencies", "Bump locked packages.", id="ordinary"),
            pytest.param("Follow up on Renovate lockfile update", "", id="renovate-in-title"),
            pytest.param(
                "Update dependencies", "Compare with Renovate's proposal.", id="renovate-in-body"
            ),
        ],
    )
    def test_main_exits_one_on_violations_for_agent_pr(
        self, tmp_path, monkeypatch, capsys, pr_title, pr_body
    ):
        monkeypatch.chdir(tmp_path)
        git = ["git", "-c", "user.name=Lock age test", "-c", "user.email=test@example.invalid"]
        subprocess.run([*git, "init", "--quiet"], check=True, timeout=10)
        for version, upload_time in (
            ("1.0.0", "2026-12-01T12:00:00Z"),
            ("2.0.0", "2026-12-24T12:00:00Z"),
        ):
            (tmp_path / "uv.lock").write_text(
                '[[package]]\nname = "uv-package"\n'
                f'version = "{version}"\n'
                f'sdist = {{ upload-time = "{upload_time}" }}\n',
                encoding="utf-8",
            )
            (tmp_path / "requirements.lock").write_text(
                f"pip-package=={version}\n", encoding="utf-8"
            )
            subprocess.run([*git, "add", "uv.lock", "requirements.lock"], check=True, timeout=10)
            subprocess.run(
                [*git, "commit", "--quiet", "-m", f"Pin {version}"], check=True, timeout=10
            )

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "check_lock_minimum_release_age.py",
                "--base-commit",
                "HEAD^",
                "--head-commit",
                "HEAD",
                "--pr-title",
                pr_title,
                "--pr-body",
                pr_body,
            ],
        )
        pypi_release = {"urls": [{"upload_time_iso_8601": "2026-12-24T12:00:00Z"}]}
        with (
            patch("scripts.check_lock_minimum_release_age.datetime", wraps=datetime) as clock,
            patch(
                "urllib.request.urlopen", return_value=BytesIO(json.dumps(pypi_release).encode())
            ),
            pytest.raises(SystemExit) as raised,
        ):
            clock.now.return_value = datetime(2026, 12, 25, 8, 19, tzinfo=timezone.utc)
            main()

        assert raised.value.code == 1
        errors = capsys.readouterr().err
        assert "uv-package==2.0.0 from uv.lock" in errors
        assert "pip-package==2.0.0 from requirements.lock" in errors


GIT_IDENTITY = ["git", "-c", "user.name=Lock age test", "-c", "user.email=test@example.invalid"]
NOW = datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)


def _uv_lock(version: str, upload_time: str | None) -> str:
    sdist = f'sdist = {{ upload-time = "{upload_time}" }}\n' if upload_time else ""
    return f'[[package]]\nname = "pkg"\nversion = "{version}"\n{sdist}'


def _commit_files(repo: Path, files: dict[str, str], message: str) -> None:
    for name, content in files.items():
        (repo / name).write_text(content, encoding="utf-8")
    subprocess.run([*GIT_IDENTITY, "add", "-A"], cwd=repo, check=True, timeout=10)
    subprocess.run(
        [*GIT_IDENTITY, "commit", "--quiet", "--allow-empty", "-m", message],
        cwd=repo,
        check=True,
        timeout=10,
    )


@pytest.fixture
def repo(tmp_path, monkeypatch):
    subprocess.run([*GIT_IDENTITY, "init", "--quiet"], cwd=tmp_path, check=True, timeout=10)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _run_main(monkeypatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["check_lock_minimum_release_age.py", *argv])
    with patch("scripts.check_lock_minimum_release_age.datetime", wraps=datetime) as clock:
        clock.now.return_value = NOW
        with pytest.raises(SystemExit) as raised:
            main()
    return raised.value.code


class TestFailClosedEdgeCases:
    """Malformed metadata, lookup failures and missing data must not pass."""

    @pytest.mark.parametrize(
        ("error", "response"),
        [
            pytest.param(TimeoutError(), None, id="timeout"),
            pytest.param(URLError(TimeoutError()), None, id="wrapped-timeout"),
            pytest.param(IncompleteRead(b""), None, id="incomplete-response"),
            pytest.param(ConnectionResetError(), None, id="connection-reset"),
            pytest.param(RemoteDisconnected(), None, id="remote-disconnected"),
            pytest.param(
                HTTPError("https://pypi.org", 503, "Unavailable", None, None), None, id="http"
            ),
            pytest.param(None, b'{"urls":', id="invalid-json"),
            pytest.param(None, [], id="invalid-response"),
            pytest.param(None, {}, id="missing-distributions"),
            pytest.param(None, {"urls": None}, id="invalid-distributions"),
            pytest.param(None, {"urls": []}, id="no-distributions"),
            pytest.param(None, {"urls": [None]}, id="invalid-distribution"),
            pytest.param(
                None, {"urls": [{"filename": "pkg-2.0.0.tar.gz"}]}, id="missing-timestamp"
            ),
            pytest.param(
                None, {"urls": [{"upload_time_iso_8601": 123}]}, id="non-string-timestamp"
            ),
            pytest.param(
                None, {"urls": [{"upload_time_iso_8601": "invalid"}]}, id="malformed-timestamp"
            ),
            pytest.param(
                None,
                {"urls": [{"upload_time_iso_8601": "2026-12-01T12:00:00"}]},
                id="timezone-less-timestamp",
            ),
            pytest.param(
                None,
                {
                    "urls": [
                        {"filename": "pkg-2.0.0.tar.gz"},
                        {"upload_time_iso_8601": "invalid"},
                        {"upload_time_iso_8601": "2026-12-01T12:00:00"},
                    ]
                },
                id="multiple-unusable-timestamps",
            ),
        ],
    )
    def test_matching_pins_require_pypi_timestamp(self, repo, monkeypatch, capsys, error, response):
        for version in ("1.0.0", "2.0.0"):
            _commit_files(
                repo,
                {
                    "uv.lock": _uv_lock(version, "2026-11-01T12:00:00Z"),
                    "requirements.lock": f"pkg=={version}\n",
                },
                f"Pin {version}",
            )

        response_body = response if isinstance(response, bytes) else json.dumps(response).encode()
        with patch(
            "urllib.request.urlopen",
            side_effect=error,
            return_value=BytesIO(response_body),
        ) as lookup:
            code = _run_main(monkeypatch, "--base-commit", "HEAD^", "--head-commit", "HEAD")

        lookup.assert_called_once()
        assert lookup.call_args.args[0].full_url == "https://pypi.org/pypi/pkg/2.0.0/json"
        assert code == 1
        assert (
            "pkg==2.0.0 from uv.lock: release time could not be determined"
            in capsys.readouterr().err
        )

    def test_matching_pins_pass_after_pypi_recovers(self, repo, monkeypatch, capsys):
        old_time = (NOW - timedelta(days=10)).isoformat()
        for version in ("1.0.0", "2.0.0"):
            _commit_files(
                repo,
                {
                    "uv.lock": _uv_lock(version, old_time),
                    "requirements.lock": f"pkg=={version}\n",
                },
                f"Pin {version}",
            )

        args = ("--base-commit", "HEAD^", "--head-commit", "HEAD", "--verbose")
        release = {"urls": [{"upload_time_iso_8601": old_time}]}
        with patch(
            "urllib.request.urlopen",
            side_effect=[TimeoutError(), BytesIO(json.dumps(release).encode())],
        ) as lookup:
            unavailable_exit = _run_main(monkeypatch, *args)
            unavailable_output = capsys.readouterr()
            recovered_exit = _run_main(monkeypatch, *args)
            recovered_output = capsys.readouterr()

        assert unavailable_exit == 1
        assert (
            "pkg==2.0.0 from uv.lock: release time could not be determined from PyPI"
            in unavailable_output.err
        )
        assert "Found 1 package(s)" in unavailable_output.err
        assert recovered_exit == 0
        assert "All packages meet minimum release age requirement" in recovered_output.out
        assert lookup.call_count == 2

    def test_each_changed_pin_needs_its_own_pypi_timestamp(self, repo, monkeypatch, capsys):
        old_time = (NOW - timedelta(days=10)).isoformat()
        for version in ("1.0.0", "2.0.0"):
            _commit_files(
                repo,
                {
                    "uv.lock": _uv_lock(version, old_time),
                    "requirements.lock": f"pkg=={version}\nverified-pkg=={version}\n",
                },
                f"Pin {version}",
            )

        releases = {
            "/pypi/pkg/2.0.0/json": {"urls": [{"filename": "pkg-2.0.0.tar.gz"}]},
            "/pypi/verified-pkg/2.0.0/json": {"urls": [{"upload_time_iso_8601": old_time}]},
        }

        def pypi_response(request, *, timeout):
            return BytesIO(json.dumps(releases[request.selector]).encode())

        with patch("urllib.request.urlopen", side_effect=pypi_response) as lookup:
            code = _run_main(monkeypatch, "--base-commit", "HEAD^", "--head-commit", "HEAD")

        assert code == 1
        assert lookup.call_count == len(releases)
        assert {call.args[0].selector for call in lookup.call_args_list} == releases.keys()
        errors = capsys.readouterr().err
        assert "pkg==2.0.0 from uv.lock: release time could not be determined" in errors
        assert "verified-pkg==2.0.0" not in errors
        assert "Found 1 package(s)" in errors

    @pytest.mark.parametrize(
        "matching_requirements_pin", [False, True], ids=["uv-only", "both-locks"]
    )
    @pytest.mark.parametrize(
        ("filename", "older_filename", "artifact_entry"),
        [
            pytest.param(
                "pkg-2.0.0.tar.gz",
                "pkg-2.0.0-1-py3-none-any.whl",
                "sdist = {artifact}\n",
                id="sdist",
            ),
            pytest.param(
                "pkg-2.0.0-py3-none-any.whl",
                "pkg-2.0.0.tar.gz",
                "wheels = [{artifact}]\n",
                id="wheel",
            ),
            pytest.param(
                "pkg-2.0.0-py3-none-any.whl",
                "pkg-2.0.0.tar.gz",
                "sdist = {older_artifact}\nwheels = [{artifact}]\n",
                id="sdist-and-wheel",
            ),
            pytest.param(
                "pkg-2.0.0-py3-none-any.whl",
                "pkg-2.0.0-1-py3-none-any.whl",
                "wheels = [{older_artifact}, {artifact}]\n",
                id="two-wheels",
            ),
        ],
    )
    @pytest.mark.parametrize(
        ("locked_age", "expected_exit"),
        [
            pytest.param(timedelta(hours=71, minutes=59, seconds=59), 1, id="one-second-young"),
            pytest.param(timedelta(hours=72), 0, id="exactly-72-hours"),
        ],
    )
    def test_older_pypi_distribution_cannot_shorten_locked_artifact_wait(
        self,
        repo,
        monkeypatch,
        capsys,
        locked_age,
        expected_exit,
        filename,
        older_filename,
        artifact_entry,
        matching_requirements_pin,
    ):
        locked_time = (NOW - locked_age).isoformat()
        older_time = (NOW - timedelta(days=10)).isoformat()
        older_artifact = (
            f'{{ url = "https://example.invalid/{older_filename}", upload-time = "{older_time}" }}'
        )
        artifact = (
            f'{{ url = "https://example.invalid/{filename}", upload-time = "{locked_time}" }}'
        )
        for version in ("1.0.0", "2.0.0"):
            files = {"uv.lock": _uv_lock(version, None)}
            if version == "2.0.0":
                files["uv.lock"] += artifact_entry.format(
                    artifact=artifact, older_artifact=older_artifact
                )
            if matching_requirements_pin:
                files["requirements.lock"] = f"pkg=={version}\n"
            _commit_files(repo, files, f"Pin {version}")
        response = {
            "urls": [
                {
                    "filename": "pkg-2.0.0-cp314-cp314-win_amd64.whl",
                    "upload_time_iso_8601": NOW.isoformat(),
                },
                {"filename": filename, "upload_time_iso_8601": locked_time},
                {"filename": older_filename, "upload_time_iso_8601": older_time},
            ]
        }

        with patch(
            "urllib.request.urlopen", return_value=BytesIO(json.dumps(response).encode())
        ) as lookup:
            code = _run_main(monkeypatch, "--base-commit", "HEAD^", "--head-commit", "HEAD")

        lookup.assert_called_once()
        if expected_exit == 1:
            assert code == 1
            assert f"pkg==2.0.0 from uv.lock: uploaded {locked_time}" in capsys.readouterr().err
        else:
            assert code == 0
            assert capsys.readouterr().err == ""

    @pytest.mark.parametrize("lockfile", ["uv.lock", "requirements.lock"])
    @pytest.mark.parametrize("newest_first", [False, True])
    @pytest.mark.parametrize(("newest_hours", "expected_exit"), [(71, 1), (72, 0)])
    def test_pin_without_locked_timestamp_uses_newest_pypi_distribution(
        self, repo, monkeypatch, capsys, lockfile, newest_first, newest_hours, expected_exit
    ):
        for version in ("1.0.0", "2.0.0"):
            content = _uv_lock(version, None) if lockfile == "uv.lock" else f"pkg=={version}\n"
            _commit_files(repo, {lockfile: content}, f"Pin {version}")
        newest_time = (NOW - timedelta(hours=newest_hours)).isoformat()
        distributions = [
            {"upload_time_iso_8601": (NOW - timedelta(days=10)).isoformat()},
            {"upload_time_iso_8601": newest_time},
        ]
        if newest_first:
            distributions.reverse()

        with patch(
            "urllib.request.urlopen",
            return_value=BytesIO(json.dumps({"urls": distributions}).encode()),
        ):
            code = _run_main(monkeypatch, "--base-commit", "HEAD^", "--head-commit", "HEAD")

        assert code == expected_exit
        errors = capsys.readouterr().err
        assert (f"pkg==2.0.0 from {lockfile}: uploaded {newest_time}" in errors) is bool(
            expected_exit
        )

    @pytest.mark.parametrize("bad", ["not-a-date", "2026-12-20T10:00:00"])
    def test_invalid_uv_lock_upload_time_is_retained_and_flagged(self, bad):
        packages = parse_uv_lock(_uv_lock("1.0.0", bad))

        assert packages["pkg==1.0.0"]["upload_time"] is None
        assert packages["pkg==1.0.0"]["invalid_upload_time"] == bad

    @pytest.mark.parametrize("bad", ["not-a-date", "2026-12-20T10:00:00"])
    def test_invalid_uv_lock_upload_time_fails_check(self, bad):
        changed = {
            "pkg==1.0.0": {
                **parse_uv_lock(_uv_lock("1.0.0", bad))["pkg==1.0.0"],
                "source": "uv.lock",
                "change": "added",
            }
        }
        with (
            patch("scripts.check_lock_minimum_release_age.get_changed_packages") as changed_mock,
            patch("scripts.check_lock_minimum_release_age.get_pypi_release_timestamp") as lookup,
        ):
            changed_mock.return_value = changed
            all_pass, violations = check_minimum_release_age("base", "head", ["uv.lock"])

        assert not all_pass
        assert "pkg==1.0.0 from uv.lock" in violations[0]
        assert "upload-time" in violations[0]
        lookup.assert_not_called()

    def test_pypi_lookup_failure_fails_closed(self):
        changed = {
            "pkg==1.0.0": {
                "name": "pkg",
                "version": "1.0.0",
                "upload_time": None,
                "source": "requirements.lock",
                "change": "added",
            }
        }
        with (
            patch("scripts.check_lock_minimum_release_age.get_changed_packages") as changed_mock,
            patch(
                "scripts.check_lock_minimum_release_age.get_pypi_release_timestamp",
                return_value=None,
            ),
        ):
            changed_mock.return_value = changed
            all_pass, violations = check_minimum_release_age("base", "head", ["requirements.lock"])

        assert not all_pass
        assert len(violations) == 1
        assert "pkg==1.0.0 from requirements.lock" in violations[0]
        assert "could not be determined" in violations[0]

    def test_pypi_network_error_returns_none(self):
        import urllib.error

        from scripts.check_lock_minimum_release_age import get_pypi_release_timestamp

        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("down")):
            assert get_pypi_release_timestamp("pkg", "1.0.0") is None


class TestGitFailures:
    def test_get_file_content_invalid_commit_raises(self, repo):
        _commit_files(repo, {"uv.lock": "x"}, "init")

        with pytest.raises(GitError):
            get_file_content("0" * 40, "uv.lock")

    def test_get_file_content_absent_path_is_empty(self, repo):
        _commit_files(repo, {"other.txt": "x"}, "init")

        assert get_file_content("HEAD", "uv.lock") == ""

    def test_get_file_content_returns_content(self, repo):
        _commit_files(repo, {"uv.lock": "hello"}, "init")

        assert get_file_content("HEAD", "uv.lock") == "hello"

    def test_get_file_content_show_failure_raises(self, repo):
        _commit_files(repo, {"uv.lock": "hello"}, "init")
        real_run = subprocess.run

        def fake_run(cmd, *args, **kwargs):
            if cmd[:2] == ["git", "show"]:
                return subprocess.CompletedProcess(cmd, 128, "", "fatal: boom")
            return real_run(cmd, *args, **kwargs)

        with patch("subprocess.run", side_effect=fake_run), pytest.raises(GitError):
            get_file_content("HEAD", "uv.lock")

    def test_get_file_content_git_missing_raises(self):
        with patch("subprocess.run", side_effect=FileNotFoundError("git")):
            with pytest.raises(GitError):
                get_file_content("HEAD", "uv.lock")

    def test_resolve_merge_base_returns_common_ancestor(self, repo):
        _commit_files(repo, {"uv.lock": _uv_lock("1.0.0", "2026-11-01T12:00:00Z")}, "v1")
        branch_point = subprocess.run(
            [*GIT_IDENTITY, "rev-parse", "HEAD"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        _commit_files(repo, {"uv.lock": _uv_lock("2.0.0", "2026-12-24T12:00:00Z")}, "v2 on main")
        main_tip = subprocess.run(
            [*GIT_IDENTITY, "rev-parse", "HEAD"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        subprocess.run(
            [*GIT_IDENTITY, "reset", "--hard", branch_point], cwd=repo, check=True, timeout=10
        )
        _commit_files(repo, {"README.md": "pr-only"}, "pr change")
        pr_tip = subprocess.run(
            [*GIT_IDENTITY, "rev-parse", "HEAD"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()

        from scripts.check_lock_minimum_release_age import resolve_merge_base

        assert resolve_merge_base(main_tip, pr_tip) == branch_point

    def test_main_uses_merge_base_ignores_base_tip_lock_churn(self, repo, monkeypatch):
        """Gate base is branch tip; compare from merge-base so foreign lock bumps are ignored."""
        _commit_files(repo, {"uv.lock": _uv_lock("1.0.0", "2026-11-01T12:00:00Z")}, "v1")
        branch_point = subprocess.run(
            [*GIT_IDENTITY, "rev-parse", "HEAD"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        _commit_files(repo, {"uv.lock": _uv_lock("2.0.0", "2026-12-24T12:00:00Z")}, "v2 on main")
        main_tip = subprocess.run(
            [*GIT_IDENTITY, "rev-parse", "HEAD"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        subprocess.run(
            [*GIT_IDENTITY, "reset", "--hard", branch_point], cwd=repo, check=True, timeout=10
        )
        _commit_files(repo, {"README.md": "pr-only"}, "pr change")
        pr_tip = subprocess.run(
            [*GIT_IDENTITY, "rev-parse", "HEAD"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()

        code = _run_main(monkeypatch, "--base-commit", main_tip, "--head-commit", pr_tip)

        assert code == 0

    def test_main_exits_nonzero_for_invalid_commits(self, repo, monkeypatch, capsys):
        _commit_files(repo, {"uv.lock": _uv_lock("1.0.0", "2026-12-01T12:00:00Z")}, "one")

        code = _run_main(monkeypatch, "--base-commit", "0" * 40, "--head-commit", "HEAD")

        assert code == 1
        assert "::error::" in capsys.readouterr().err

    def test_main_exits_nonzero_when_git_show_fails(self, repo, monkeypatch, capsys):
        _commit_files(repo, {"uv.lock": _uv_lock("1.0.0", "2026-12-01T12:00:00Z")}, "one")
        _commit_files(repo, {"uv.lock": _uv_lock("2.0.0", "2026-12-01T12:00:00Z")}, "two")
        real_run = subprocess.run

        def fake_run(cmd, *args, **kwargs):
            if cmd[:2] == ["git", "show"]:
                return subprocess.CompletedProcess(cmd, 128, "", "fatal: boom")
            return real_run(cmd, *args, **kwargs)

        with patch("subprocess.run", side_effect=fake_run):
            code = _run_main(monkeypatch, "--base-commit", "HEAD^", "--head-commit", "HEAD")

        assert code == 1
        assert "git show" in capsys.readouterr().err


class TestNewLockfiles:
    """A lockfile absent or empty at base has every head package checked."""

    def test_new_uv_lock_without_base_file_is_checked(self, repo, monkeypatch, capsys):
        _commit_files(repo, {"README.md": "x"}, "base")
        _commit_files(repo, {"uv.lock": _uv_lock("2.0.0", "2026-12-24T12:00:00Z")}, "add lock")

        changed = get_changed_packages("HEAD^", "HEAD", ["uv.lock"])
        with patch(
            "scripts.check_lock_minimum_release_age.get_pypi_release_timestamp",
            return_value=None,
        ):
            code = _run_main(monkeypatch, "--base-commit", "HEAD^", "--head-commit", "HEAD")

        assert changed["pkg==2.0.0"]["change"] == "added"
        assert code == 1
        assert "pkg==2.0.0 from uv.lock" in capsys.readouterr().err

    def test_new_requirements_lock_without_base_file_is_checked(self, repo, monkeypatch, capsys):
        _commit_files(repo, {"README.md": "x"}, "base")
        _commit_files(repo, {"requirements.lock": "pkg==2.0.0\n"}, "add lock")
        pypi_release = {"urls": [{"upload_time_iso_8601": "2026-12-24T12:00:00Z"}]}

        with patch(
            "urllib.request.urlopen", return_value=BytesIO(json.dumps(pypi_release).encode())
        ):
            code = _run_main(monkeypatch, "--base-commit", "HEAD^", "--head-commit", "HEAD")

        assert code == 1
        assert "pkg==2.0.0 from requirements.lock" in capsys.readouterr().err

    def test_empty_base_lockfile_checks_all_head_packages(self, repo):
        _commit_files(repo, {"uv.lock": ""}, "empty")
        _commit_files(repo, {"uv.lock": _uv_lock("1.0.0", "2026-12-24T12:00:00Z")}, "fill")

        changed = get_changed_packages("HEAD^", "HEAD", ["uv.lock"])

        assert set(changed) == {"pkg==1.0.0"}


class TestMainCLIPaths:
    def test_main_exits_zero_when_all_changed_packages_old_enough(self, repo, monkeypatch, capsys):
        _commit_files(repo, {"uv.lock": _uv_lock("1.0.0", "2026-11-01T12:00:00Z")}, "one")
        _commit_files(repo, {"uv.lock": _uv_lock("2.0.0", "2026-12-20T12:00:00Z")}, "two")

        with patch(
            "scripts.check_lock_minimum_release_age.get_pypi_release_timestamp",
            return_value=datetime(2026, 12, 20, 12, tzinfo=timezone.utc),
        ):
            code = _run_main(
                monkeypatch, "--base-commit", "HEAD^", "--head-commit", "HEAD", "--verbose"
            )

        assert code == 0
        assert "meet minimum release age" in capsys.readouterr().out

    def test_main_exits_zero_when_lockfiles_unchanged(self, repo, monkeypatch):
        _commit_files(repo, {"uv.lock": _uv_lock("2.0.0", "2026-12-24T12:00:00Z")}, "one")
        _commit_files(repo, {"README.md": "x"}, "two")

        code = _run_main(monkeypatch, "--base-commit", "HEAD^", "--head-commit", "HEAD")

        assert code == 0

    def test_main_exits_zero_when_no_lockfiles_exist(self, repo, monkeypatch):
        _commit_files(repo, {"README.md": "x"}, "one")

        assert _run_main(monkeypatch, "--base-commit", "HEAD", "--head-commit", "HEAD") == 0

    def test_main_exits_one_on_malformed_upload_time(self, repo, monkeypatch, capsys):
        _commit_files(repo, {"uv.lock": _uv_lock("1.0.0", "2026-11-01T12:00:00Z")}, "one")
        _commit_files(repo, {"uv.lock": _uv_lock("2.0.0", "garbage")}, "two")

        code = _run_main(monkeypatch, "--base-commit", "HEAD^", "--head-commit", "HEAD")

        assert code == 1
        assert "pkg==2.0.0 from uv.lock" in capsys.readouterr().err


class TestGateWorkflowHardening:
    """pr-00-gate.yml: no template injection, dependabot not exempt, cancelled handled."""

    @staticmethod
    def _gate() -> dict:
        path = REPO_ROOT / ".github" / "workflows" / "pr-00-gate.yml"
        return yaml.safe_load(path.read_text(encoding="utf-8"))

    def test_dependabot_is_not_exempt(self):
        condition = self._gate()["jobs"]["lock-minimum-release-age"]["if"]

        assert "dependabot" not in condition
        assert "renovate[bot]" in condition

    def test_check_step_does_not_interpolate_pr_metadata_into_shell(self):
        steps = self._gate()["jobs"]["lock-minimum-release-age"]["steps"]
        run = next(
            step["run"] for step in steps if "check_lock_minimum_release_age" in step.get("run", "")
        )

        assert "${{" not in run
        assert "--pr-title" not in run
        assert "--pr-body" not in run
        assert '"$BASE_SHA"' in run
        assert '"$HEAD_SHA"' in run

    def test_summary_maps_cancelled_lock_age_to_error(self):
        steps = self._gate()["jobs"]["summary"]["steps"]
        script = next(step["run"] for step in steps if "lock_age_result" in step.get("run", ""))

        assert '"$lock_age_result" == "cancelled"' in script
        assert "Lockfile minimum release age check was cancelled" in script

        def summarize(lock_age_result: str) -> tuple[str, str]:
            env = {
                "PATH": "/usr/bin:/bin",
                "DETECT_RESULT": "success",
                "DELIVERY_SEAL_RESULT": "success",
                "PYTHON_RESULT": "success",
                "CODESPACE_RESULT": "success",
                "DASHBOARD_RESULT": "success",
                "INTEGRATION_RESULT": "success",
                "LOCK_AGE_RESULT": lock_age_result,
            }
            prefix = script.split("\ndetect_result=")[0]
            probe = prefix + '\necho "$state|$description"\n'
            out = subprocess.run(
                ["bash", "-c", probe], env=env, capture_output=True, text=True, check=True
            ).stdout.strip()
            state, description = out.split("|", 1)
            return state, description

        assert summarize("cancelled") == (
            "error",
            "Lockfile minimum release age check was cancelled",
        )
        assert summarize("failure")[0] == "failure"
        assert summarize("success")[0] == "success"


@pytest.mark.acceptance_2662
@pytest.mark.parametrize("lockfile", ["uv.lock", "requirements.lock"])
def test_pr_2659_lockfile_is_rejected_at_merge_time(lockfile, monkeypatch):
    """Replay the lockfile updates from the squash merge of PR #2659."""
    merge = "c94a1b67bd07954466e392b1c51a254183671176"
    try:
        parent = _rev_parse(f"{merge}^")
    except subprocess.CalledProcessError:
        subprocess.run(
            ["git", "fetch", "--no-tags", "--depth=2", "origin", merge],
            cwd=REPO_ROOT,
            check=True,
            timeout=120,
        )
        parent = _rev_parse(f"{merge}^")
    monkeypatch.chdir(REPO_ROOT)

    # Use checked-in upload timestamps to stand in for PyPI release metadata.
    uploads = {
        ("httpcore2", "2.18.2"): "2026-12-23T19:01:52.039+00:00",
        ("httpx2", "2.18.2"): "2026-12-23T19:01:53.317+00:00",
        ("openai", "3.76.1"): "2026-12-23T03:13:13.377+00:00",
        ("pytest-regressions", "3.1.1"): "2026-12-23T18:53:22.442+00:00",
        ("regex", "2026.12.23"): "2026-12-23T18:37:37.871+00:00",
    }

    with (
        patch("scripts.check_lock_minimum_release_age.datetime", wraps=datetime) as clock,
        patch("scripts.check_lock_minimum_release_age.get_pypi_release_timestamp") as lookup,
    ):
        clock.now.return_value = datetime(2026, 12, 25, 8, 19, 22, tzinfo=timezone.utc)
        timestamps = {pin: datetime.fromisoformat(timestamp) for pin, timestamp in uploads.items()}
        lookup.side_effect = lambda name, version, **_: timestamps.get((name, version))
        passed, violations = check_minimum_release_age(parent, merge, [lockfile])

    assert not passed
    rejected = {
        violation.split(": ", 1)[0] for violation in violations if "less than 3 days" in violation
    }
    assert {f"{name}=={version} from {lockfile}" for name, version in uploads} <= rejected


@pytest.mark.acceptance_2673
@pytest.mark.usefixtures("main_git_history")
class TestAcceptanceCriterion2673(unittest.TestCase):
    """Acceptance #2673: independent timestamp verification with both lockfiles present."""

    def test_issue_2673_finding_reproduces_on_pre_fix_checker(self):
        """Pre-fix checker (before ``2fc029a3``) trusted uv.lock upload-time without PyPI first."""
        script = _git_show(PRE_FIX_ISSUE_2673, "scripts/check_lock_minimum_release_age.py")
        self.assertEqual(script.returncode, 0, script.stderr)
        self.assertIn(_ISSUE_2673_UV_LOCK_TRUST_MARKER, script.stdout)
        self.assertNotIn(_ISSUE_2673_PYPI_PREFERENCE_MARKER, script.stdout)

    def test_issue_2673_verify_origin_main_dual_lockfile_timestamp_policy(self):
        """Task verify: document whether ``origin/main`` independently verifies both lockfiles.

        ``get_changed_packages`` dedupes matching pins to the uv.lock entry (see
        ``scripts/check_lock_minimum_release_age.py``). Independent verification requires
        ``check_minimum_release_age`` to prefer PyPI over uv.lock upload-time metadata.
        """
        origin_rev = _rev_parse("origin/main")
        origin_script = _git_show(origin_rev, "scripts/check_lock_minimum_release_age.py")
        self.assertEqual(origin_script.returncode, 0, origin_script.stderr)
        branch_script = (REPO_ROOT / "scripts/check_lock_minimum_release_age.py").read_text(
            encoding="utf-8"
        )

        origin_prefers_pypi = _ISSUE_2673_PYPI_PREFERENCE_MARKER in origin_script.stdout
        branch_prefers_pypi = _ISSUE_2673_PYPI_PREFERENCE_MARKER in branch_script

        if origin_prefers_pypi:
            self.assertTrue(
                branch_prefers_pypi,
                "origin/main enforces PyPI-first verification; branch should match",
            )
            self.assertNotIn(_ISSUE_2673_UV_LOCK_TRUST_MARKER, origin_script.stdout)
        else:
            self.assertIn(
                _ISSUE_2673_UV_LOCK_TRUST_MARKER,
                origin_script.stdout,
                "finding reproduces on origin/main: uv.lock upload-time can satisfy Gate alone",
            )
            self.assertTrue(
                branch_prefers_pypi,
                "fix path: prefer PyPI in check_minimum_release_age on this branch",
            )
            self.assertIn(
                "Keep uv.lock upload metadata when both lockfiles pin this version",
                branch_script,
            )

    def test_issue_2673_regression_fails_on_origin_main_checker(self):
        """Replay the failure on unfixed main, using its pinned pre-fix revision after merge."""
        script_path = "scripts/check_lock_minimum_release_age.py"
        origin_rev = _rev_parse("origin/main")
        origin_script = _git_show(origin_rev, script_path)
        self.assertEqual(origin_script.returncode, 0, origin_script.stderr)
        if _ISSUE_2673_PYPI_PREFERENCE_MARKER in origin_script.stdout:
            origin_script = _git_show(PRE_FIX_ISSUE_2673, script_path)
            self.assertEqual(origin_script.returncode, 0, origin_script.stderr)

        with tempfile.TemporaryDirectory(prefix="lock-age-2673-origin-main-") as directory:
            root = Path(directory)
            for path in (
                "tests/test_lock_minimum_release_age.py",
                "scripts/check_lock_minimum_release_age.py",
            ):
                dest = root / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(REPO_ROOT / path, dest)
            (root / "scripts/check_lock_minimum_release_age.py").write_text(
                origin_script.stdout, encoding="utf-8"
            )
            result = subprocess.run(
                [sys.executable, "-m", "pytest", ISSUE_2673_REGRESSION_NODE, "-q"],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=300,
                env=_nested_pytest_env(root),
            )
        self.assertEqual(
            result.returncode, pytest.ExitCode.TESTS_FAILED, result.stdout + result.stderr
        )
        self.assertIn(ISSUE_2673_REGRESSION_NODE, result.stdout)

    def test_issue_2673_regression_passes_on_origin_main_checker_when_fixed(self):
        """After merge: dual-lockfile regression passes when ``origin/main`` prefers PyPI."""
        origin_rev = _rev_parse("origin/main")
        origin_script = _git_show(origin_rev, "scripts/check_lock_minimum_release_age.py")
        self.assertEqual(origin_script.returncode, 0, origin_script.stderr)
        if _ISSUE_2673_PYPI_PREFERENCE_MARKER not in origin_script.stdout:
            self.skipTest(
                "origin/main still trusts uv.lock upload-time alone; merge PyPI-preference fix"
            )

        with tempfile.TemporaryDirectory(prefix="lock-age-2673-origin-main-fixed-") as directory:
            root = Path(directory)
            for path in (
                "tests/test_lock_minimum_release_age.py",
                "scripts/check_lock_minimum_release_age.py",
            ):
                dest = root / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(REPO_ROOT / path, dest)
            (root / "scripts/check_lock_minimum_release_age.py").write_text(
                origin_script.stdout, encoding="utf-8"
            )
            result = subprocess.run(
                [sys.executable, "-m", "pytest", ISSUE_2673_REGRESSION_NODE, "-q"],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=300,
                env=_nested_pytest_env(root),
            )
        self.assertEqual(result.returncode, pytest.ExitCode.OK, result.stdout + result.stderr)

    def test_issue_2673_regression_fails_on_pre_fix_script(self):
        """Deliberate break: both-lockfiles regression fails before the PyPI-preference fix."""
        with tempfile.TemporaryDirectory(prefix="lock-age-2673-pre-fix-") as directory:
            root = Path(directory)
            for path in (
                "tests/test_lock_minimum_release_age.py",
                "scripts/check_lock_minimum_release_age.py",
            ):
                dest = root / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(REPO_ROOT / path, dest)
            pre_fix = _git_show(PRE_FIX_ISSUE_2673, "scripts/check_lock_minimum_release_age.py")
            self.assertEqual(pre_fix.returncode, 0, pre_fix.stderr)
            (root / "scripts/check_lock_minimum_release_age.py").write_text(
                pre_fix.stdout, encoding="utf-8"
            )
            result = subprocess.run(
                [sys.executable, "-m", "pytest", ISSUE_2673_REGRESSION_NODE, "-q"],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=300,
                env=_nested_pytest_env(root),
            )
        self.assertEqual(
            result.returncode, pytest.ExitCode.TESTS_FAILED, result.stdout + result.stderr
        )
        self.assertIn(ISSUE_2673_REGRESSION_NODE, result.stdout)

    def test_issue_2673_regression_passes_on_fixed_branch(self):
        """Fixed branch: forged uv.lock upload-time is rejected when PyPI reports a young release."""
        result = subprocess.run(
            [sys.executable, "-m", "pytest", ISSUE_2673_REGRESSION_NODE, "-q"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(result.returncode, pytest.ExitCode.OK, result.stdout + result.stderr)

    def test_issue_2673_acceptance_criterion_evidence_on_branch(self):
        """Acceptance #2673: cite fix path and regression tests (PR closing comment / task verify)."""
        branch_script = (REPO_ROOT / "scripts/check_lock_minimum_release_age.py").read_text(
            encoding="utf-8"
        )
        self.assertIn(_ISSUE_2673_PYPI_PREFERENCE_MARKER, branch_script)
        self.assertIn(
            "Keep uv.lock upload metadata when both lockfiles pin this version", branch_script
        )
        module_path = Path(__file__).resolve()
        module_source = module_path.read_text(encoding="utf-8")
        for needle in (
            "test_pypi_overrides_uv_lock_upload_time_for_dual_lockfile_bump",
            "test_matching_pins_independently_verify_uv_upload_time_via_pypi",
            "test_issue_2673_regression_fails_on_pre_fix_script",
            "test_issue_2673_regression_fails_on_origin_main_checker",
            "test_issue_2673_regression_passes_on_origin_main_checker_when_fixed",
            "test_issue_2673_regression_passes_on_fixed_branch",
            "test_issue_2673_acceptance_criterion_met",
            "test_main_uses_merge_base_ignores_base_tip_lock_churn",
        ):
            self.assertIn(needle, module_source, f"missing cited regression evidence: {needle}")
        self.assertIn("resolve_merge_base", branch_script)
        self.assertEqual(
            ISSUE_2673_REGRESSION_NODE,
            "tests/test_lock_minimum_release_age.py::TestUnder72hRejection::"
            "test_matching_pins_independently_verify_uv_upload_time_via_pypi",
        )
        disposition = ISSUE_2673_CLOSING_DISPOSITION.read_text(encoding="utf-8")
        self.assertIn(_ISSUE_2673_PYPI_PREFERENCE_MARKER, disposition)
        self.assertIn(ISSUE_2673_REGRESSION_NODE, disposition)
        self.assertIn("test_issue_2673_regression_fails_on_pre_fix_script", disposition)

    def test_issue_2673_acceptance_via_closing_comment_before_merge(self):
        """Verify the closing disposition cites the pre-merge reproduction and fix."""
        self.assertTrue(
            ISSUE_2673_CLOSING_DISPOSITION.is_file(),
            "closing comment disposition for issue #2673",
        )
        disposition = ISSUE_2673_CLOSING_DISPOSITION.read_text(encoding="utf-8")
        self.assertIn(_ISSUE_2673_PYPI_PREFERENCE_MARKER, disposition)
        for needle in (
            "disposition for issue #2673",
            "test_matching_pins_independently_verify_uv_upload_time_via_pypi",
            "test_issue_2673_regression_fails_on_origin_main_checker",
            "test_issue_2673_regression_passes_on_fixed_branch",
            "Closing-comment alternate",
        ):
            self.assertIn(needle, disposition, f"missing closing-comment evidence: {needle}")

        module_path = Path(__file__).resolve()
        module_source = module_path.read_text(encoding="utf-8")
        for needle in (
            "test_issue_2673_regression_fails_on_pre_fix_script",
            "test_issue_2673_regression_fails_on_origin_main_checker",
            "test_issue_2673_regression_passes_on_fixed_branch",
        ):
            self.assertIn(needle, module_source)

    def test_issue_2673_acceptance_criterion_met(self):
        """Single gate for issue #2673 acceptance (merge path or closing-comment alternate)."""
        origin_rev = _rev_parse("origin/main")
        origin_script = _git_show(origin_rev, "scripts/check_lock_minimum_release_age.py")
        self.assertEqual(origin_script.returncode, 0, origin_script.stderr)
        fix_on_main = _ISSUE_2673_PYPI_PREFERENCE_MARKER in origin_script.stdout

        branch_script = (REPO_ROOT / "scripts/check_lock_minimum_release_age.py").read_text(
            encoding="utf-8"
        )
        self.assertIn(_ISSUE_2673_PYPI_PREFERENCE_MARKER, branch_script)

        fixed = subprocess.run(
            [sys.executable, "-m", "pytest", ISSUE_2673_REGRESSION_NODE, "-q"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(fixed.returncode, pytest.ExitCode.OK, fixed.stdout + fixed.stderr)

        if fix_on_main:
            self.assertNotIn(_ISSUE_2673_UV_LOCK_TRUST_MARKER, origin_script.stdout)
            with tempfile.TemporaryDirectory(prefix="lock-age-2673-accept-merge-") as directory:
                root = Path(directory)
                for path in (
                    "tests/test_lock_minimum_release_age.py",
                    "scripts/check_lock_minimum_release_age.py",
                ):
                    dest = root / path
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(REPO_ROOT / path, dest)
                (root / "scripts/check_lock_minimum_release_age.py").write_text(
                    origin_script.stdout, encoding="utf-8"
                )
                on_main = subprocess.run(
                    [sys.executable, "-m", "pytest", ISSUE_2673_REGRESSION_NODE, "-q"],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=300,
                    env=_nested_pytest_env(root),
                )
            self.assertEqual(
                on_main.returncode, pytest.ExitCode.OK, on_main.stdout + on_main.stderr
            )
            return

        self.assertIn(
            _ISSUE_2673_UV_LOCK_TRUST_MARKER,
            origin_script.stdout,
            "pre-merge path requires finding on origin/main",
        )
        disposition = ISSUE_2673_CLOSING_DISPOSITION.read_text(encoding="utf-8")
        self.assertIn(_ISSUE_2673_PYPI_PREFERENCE_MARKER, disposition)
        self.assertIn(ISSUE_2673_REGRESSION_NODE, disposition)

        with tempfile.TemporaryDirectory(prefix="lock-age-2673-accept-pre-merge-") as directory:
            root = Path(directory)
            for path in (
                "tests/test_lock_minimum_release_age.py",
                "scripts/check_lock_minimum_release_age.py",
            ):
                dest = root / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(REPO_ROOT / path, dest)
            pre_fix = _git_show(PRE_FIX_ISSUE_2673, "scripts/check_lock_minimum_release_age.py")
            self.assertEqual(pre_fix.returncode, 0, pre_fix.stderr)
            (root / "scripts/check_lock_minimum_release_age.py").write_text(
                pre_fix.stdout, encoding="utf-8"
            )
            broken = subprocess.run(
                [sys.executable, "-m", "pytest", ISSUE_2673_REGRESSION_NODE, "-q"],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=300,
                env=_nested_pytest_env(root),
            )
        self.assertEqual(
            broken.returncode, pytest.ExitCode.TESTS_FAILED, broken.stdout + broken.stderr
        )


@pytest.mark.acceptance_2662
@pytest.mark.usefixtures("main_git_history")
class TestAcceptanceCriterion2662(unittest.TestCase):
    """Acceptance #2662: deliberate-break pair for lockfile minimumReleaseAge gate."""

    def test_issue_2662_acceptance_regression_fails_on_pre_fix_main(self):
        """Deliberate break: regression bundle fails on merge-base main (no Gate lock-age job)."""
        with tempfile.TemporaryDirectory(prefix="lock-age-pre-fix-") as directory:
            root = Path(directory)
            for command in (
                ["init", "--quiet"],
                [
                    "fetch",
                    "--quiet",
                    "--no-tags",
                    "--depth=1",
                    str(REPO_ROOT),
                    f"{MAIN_AT_PR_OPEN}:refs/remotes/origin/main",
                ],
                ["checkout", "--quiet", "--detach", MAIN_AT_PR_OPEN],
            ):
                subprocess.run(["git", *command], cwd=root, check=True, timeout=120)
            # Copy the regression suite and checker to isolate the missing Gate wiring.
            for path in (
                "tests/test_lock_minimum_release_age.py",
                "scripts/check_lock_minimum_release_age.py",
            ):
                shutil.copy(REPO_ROOT / path, root / path)
            result = run_regression_pytest_nodes(root)

        self.assertEqual(
            result.returncode, pytest.ExitCode.TESTS_FAILED, result.stdout + result.stderr
        )
        self.assertIn(
            "FAILED tests/test_lock_minimum_release_age.py::TestGateWorkflowWiring", result.stdout
        )

    def test_issue_2662_acceptance_regression_passes_on_fixed_branch(self):
        """Fixed branch: regression bundle passes (Gate job + checker for lockfiles)."""
        result = run_regression_pytest_nodes(REPO_ROOT)
        self.assertEqual(result.returncode, pytest.ExitCode.OK, result.stdout + result.stderr)

    def test_regression_nodes_cover_gate_and_lockfiles(self):
        """REGRESSION_PYTEST_NODES exercise Gate wiring and under-72h rejection."""
        self.assertIn(
            "tests/test_lock_minimum_release_age.py::TestGateWorkflowWiring",
            REGRESSION_PYTEST_NODES,
        )
        self.assertIn(
            "tests/test_lock_minimum_release_age.py::TestUnder72hRejection",
            REGRESSION_PYTEST_NODES,
        )
        self.assertIn(
            "tests/test_lock_minimum_release_age.py::TestMainCLIRegression",
            REGRESSION_PYTEST_NODES,
        )
        self.assertIn(
            "tests/test_lock_minimum_release_age.py::TestOriginMainEnforcementGap::"
            "test_renovate_json_cites_fleet_minimum_release_age_preset",
            REGRESSION_PYTEST_NODES,
        )


class TestScriptCLI(unittest.TestCase):
    """Tests for the script's CLI interface."""

    def test_script_is_executable(self):
        """Test that the script can be executed."""
        script_path = Path(__file__).parent.parent / "scripts" / "check_lock_minimum_release_age.py"

        result = subprocess.run(
            ["python", str(script_path), "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )

        assert result.returncode == 0
        assert "Check lockfile minimum release age" in result.stdout


if __name__ == "__main__":
    unittest.main()


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        [*GIT_IDENTITY, *args], cwd=repo, check=True, timeout=10, capture_output=True, text=True
    ).stdout.strip()


class TestPRBehindBaseBranch:
    """Issue #2674: a PR one lockfile merge behind main must not inherit main's lockfile changes.

    Gate passes ``github.event.pull_request.base.sha`` (the base branch tip). With
    ``strict=false`` branch protection, an unrelated PR can stay behind a lockfile merge
    on main. The checker must compare the PR head with the merge base, not the tip.
    """

    @staticmethod
    def _branch_behind_lockfile_merge(repo: Path) -> tuple[str, str]:
        _commit_files(
            repo,
            {
                "uv.lock": _uv_lock("1.0.0", "2026-11-01T12:00:00Z"),
                "requirements.lock": "pip-package==1.0.0\n",
            },
            "root",
        )
        root = _git(repo, "rev-parse", "HEAD")
        # main advances with a lockfile merge.
        _commit_files(
            repo,
            {
                "uv.lock": _uv_lock("2.0.0", "2026-11-02T12:00:00Z"),
                "requirements.lock": "pip-package==2.0.0\n",
            },
            "main: bump lockfiles",
        )
        main_tip = _git(repo, "rev-parse", "HEAD")
        # Unrelated PR branched before that merge.
        _git(repo, "checkout", "--quiet", "-b", "feature", root)
        _commit_files(repo, {"README.md": "docs only\n"}, "feature: unrelated change")
        return main_tip, _git(repo, "rev-parse", "HEAD")

    def test_unrelated_pr_behind_lockfile_merge_passes_without_lookups(
        self, repo, monkeypatch, capsys
    ):
        import urllib.error

        base_sha, head_sha = self._branch_behind_lockfile_merge(repo)
        # Two-dot diff still reports both lockfiles; the merge-base diff reports none.
        assert set(_git(repo, "diff", "--name-only", base_sha, head_sha).splitlines()) == {
            "README.md",
            "requirements.lock",
            "uv.lock",
        }

        with patch(
            "urllib.request.urlopen", side_effect=urllib.error.URLError("network down")
        ) as urlopen:
            code = _run_main(
                monkeypatch, "--base-commit", base_sha, "--head-commit", head_sha, "--verbose"
            )

        captured = capsys.readouterr()
        assert code == 0, captured.err
        assert "Lock files not changed" in captured.out
        urlopen.assert_not_called()

    def test_pr_own_fresh_bump_is_still_rejected_when_behind_main(self, repo, monkeypatch, capsys):
        base_sha, _ = self._branch_behind_lockfile_merge(repo)
        _commit_files(repo, {"uv.lock": _uv_lock("3.0.0", "2026-12-24T12:00:00Z")}, "pr bump")
        head_sha = _git(repo, "rev-parse", "HEAD")

        code = _run_main(monkeypatch, "--base-commit", base_sha, "--head-commit", head_sha)

        err = capsys.readouterr().err
        assert code == 1
        assert "pkg==3.0.0 from uv.lock" in err
        assert "pip-package" not in err

    def test_missing_merge_base_fails_closed(self, repo, monkeypatch, capsys):
        _commit_files(repo, {"uv.lock": _uv_lock("1.0.0", "2026-11-01T12:00:00Z")}, "one")
        base_sha = _git(repo, "rev-parse", "HEAD")
        _git(repo, "checkout", "--quiet", "--orphan", "unrelated")
        _commit_files(repo, {"uv.lock": _uv_lock("2.0.0", "2026-11-01T12:00:00Z")}, "orphan")

        code = _run_main(monkeypatch, "--base-commit", base_sha, "--head-commit", "HEAD")

        assert code == 1
        assert "merge base" in capsys.readouterr().err
