#!/usr/bin/env python3
"""
Lockfile minimum release age checker for Gate.

Inspects requirements.lock and uv.lock diffs between base and head commits,
using uv.lock upload-time metadata and PyPI release timestamps to enforce
the 3-day minimumReleaseAge policy from .github/renovate.json.

When both lockfiles bump the same package version, ``get_changed_packages`` keeps
the uv.lock entry (including upload-time) and skips the duplicate requirements.lock
pin. ``check_minimum_release_age`` requires a usable PyPI release timestamp for
each changed pin and also checks the newest locked upload timestamp when present.
Without a locked timestamp, the newest PyPI distribution of the version must meet
the minimum age, because any of its distributions could be installed.

Exits 0 if all newly bumped packages meet the minimum age.
Exits 1 if any newly bumped package is under 3 days old or its age cannot be verified.
"""

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from http.client import HTTPException
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Minimum release age from .github/renovate.json (3 days)
MINIMUM_RELEASE_AGE_DAYS = 3
MINIMUM_RELEASE_AGE = timedelta(days=MINIMUM_RELEASE_AGE_DAYS)


class GitError(RuntimeError):
    """Raised when a git command fails for a reason other than an absent path."""


def parse_uv_lock(lock_content: str) -> Dict[str, Any]:
    """Parse uv.lock and retain the newest upload time for each package pin."""
    packages = {}

    # Parse the TOML-like structure manually
    # Look for [[package]] sections
    package_pattern = re.compile(
        r'\[\[package\]\]\s*name\s*=\s*"([^"]+)"\s*version\s*=\s*"([^"]+)"', re.MULTILINE
    )

    upload_time_pattern = re.compile(r'upload-time\s*=\s*"([^"]+)"', re.MULTILINE)

    # Find all package sections
    package_matches = list(package_pattern.finditer(lock_content))

    for i, match in enumerate(package_matches):
        pkg_name = match.group(1)
        pkg_version = match.group(2)

        # Find upload-time in the same package section
        # The package section starts at match.start() and goes to the next [[package]] or end
        start_pos = match.start()
        end_pos = len(lock_content)
        if i + 1 < len(package_matches):
            end_pos = package_matches[i + 1].start()

        section_content = lock_content[start_pos:end_pos]
        if "source = { editable =" in section_content or "source = { virtual =" in section_content:
            continue

        pkg_info: dict[str, Any] = {
            "name": pkg_name,
            "version": pkg_version,
            "upload_time": None,
        }
        timestamps = []

        for upload_time_str in upload_time_pattern.findall(section_content):
            try:
                upload_time = datetime.fromisoformat(upload_time_str.replace("Z", "+00:00"))
                if upload_time.tzinfo is None:
                    raise ValueError("upload-time has no timezone")
            except ValueError:
                pkg_info["invalid_upload_time"] = upload_time_str
                break
            timestamps.append(upload_time)
        else:
            pkg_info["upload_time"] = max(timestamps, default=None)

        packages[f"{pkg_name}=={pkg_version}"] = pkg_info

    return packages


def parse_requirements_lock(lock_content: str) -> Dict[str, Dict[str, Any]]:
    """Parse requirements.lock file content and extract package versions."""
    packages = {}

    # requirements.lock format: package==version followed by # comments
    # or package==version ; markers
    pattern = re.compile(
        r"^([A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?)\s*==\s*([^\s#;]+)", re.MULTILINE
    )

    for match in pattern.finditer(lock_content):
        pkg_name = match.group(1)
        pkg_version = match.group(3)
        packages[f"{pkg_name}=={pkg_version}"] = {
            "name": pkg_name,
            "version": pkg_version,
            "upload_time": None,  # requirements.lock doesn't have upload times
        }

    return packages


def _run_git(args: List[str]) -> subprocess.CompletedProcess:
    """Run git, raising GitError when git cannot be executed or times out."""
    try:
        return subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GitError(f"git {' '.join(args)} could not run: {exc}") from exc


def get_file_content(commit: str, file_path: str) -> str:
    """Get file content from a commit; return "" only when the path is absent there.

    Raises GitError for an invalid commit or any unexpected git failure.
    """
    verify = _run_git(["rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}"])
    if verify.returncode != 0:
        raise GitError(f"invalid commit {commit!r}: {verify.stderr.strip()}")

    exists = _run_git(["cat-file", "-e", f"{commit}:{file_path}"])
    if exists.returncode != 0:
        # Commit is valid, so a failing cat-file means the path is absent.
        return ""

    result = _run_git(["show", f"{commit}:{file_path}"])
    if result.returncode != 0:
        raise GitError(f"git show {commit}:{file_path} failed: {result.stderr.strip()}")
    return result.stdout


def resolve_merge_base(base_commit: str, head_commit: str) -> str:
    """Return the merge base of base and head, so only the PR's own changes are checked.

    Gate passes the base branch tip, which may have advanced past the PR's branch
    point. Comparing against the tip would attribute lockfile changes made on the
    base branch to the PR. Raises GitError when no merge base can be resolved.
    """
    result = _run_git(["merge-base", base_commit, head_commit])
    merge_base = result.stdout.strip()
    if result.returncode != 0 or not merge_base:
        raise GitError(
            f"could not resolve merge base of {base_commit!r} and {head_commit!r}: "
            f"{result.stderr.strip() or 'no common ancestor'}"
        )
    return merge_base


def get_changed_packages(
    base_commit: str, head_commit: str, lock_files: List[str]
) -> Dict[str, Dict[str, Any]]:
    """Get packages that changed between base and head commits."""
    changed_packages = {}

    for lock_file in lock_files:
        if lock_file == "uv.lock":
            base_content = get_file_content(base_commit, lock_file)
            head_content = get_file_content(head_commit, lock_file)

            if head_content:
                # An absent/empty base lockfile means every head package is new.
                base_packages = parse_uv_lock(base_content or "")
                head_packages = parse_uv_lock(head_content)

                # Build a mapping by package name for base
                base_by_name = {}
                for pkg_key, pkg_info in base_packages.items():
                    pkg_name = pkg_info["name"]
                    base_by_name[pkg_name] = pkg_info

                # Find packages that are new or have different versions
                for pkg_key, pkg_info in head_packages.items():
                    pkg_name = pkg_info["name"]
                    if pkg_name not in base_by_name:
                        # New package in head
                        changed_packages[pkg_key] = {
                            **pkg_info,
                            "source": lock_file,
                            "change": "added",
                        }
                    elif base_by_name[pkg_name]["version"] != pkg_info["version"]:
                        # Version changed
                        changed_packages[pkg_key] = {
                            **pkg_info,
                            "source": lock_file,
                            "change": "version_bump",
                            "old_version": base_by_name[pkg_name]["version"],
                        }

        elif lock_file == "requirements.lock":
            base_content = get_file_content(base_commit, lock_file)
            head_content = get_file_content(head_commit, lock_file)

            if head_content:
                base_packages = parse_requirements_lock(base_content or "")
                head_packages = parse_requirements_lock(head_content)

                # Build a mapping by package name for base
                base_by_name = {}
                for pkg_key, pkg_info in base_packages.items():
                    pkg_name = pkg_info["name"]
                    base_by_name[pkg_name] = pkg_info

                for pkg_key, pkg_info in head_packages.items():
                    # Keep uv.lock upload metadata when both lockfiles pin this version.
                    if pkg_key in changed_packages:
                        continue
                    pkg_name = pkg_info["name"]
                    if pkg_name not in base_by_name:
                        changed_packages[pkg_key] = {
                            **pkg_info,
                            "source": lock_file,
                            "change": "added",
                        }
                    elif base_by_name[pkg_name]["version"] != pkg_info["version"]:
                        changed_packages[pkg_key] = {
                            **pkg_info,
                            "source": lock_file,
                            "change": "version_bump",
                            "old_version": base_by_name[pkg_name]["version"],
                        }

    return changed_packages


def get_pypi_release_timestamp(
    package: str, version: str, *, newest: bool = False
) -> datetime | None:
    """Get the earliest (or newest) distribution upload timestamp for a PyPI release."""
    import urllib.request

    try:
        url = f"https://pypi.org/pypi/{package}/{version}/json"
        req = urllib.request.Request(url)
        req.add_header("Accept", "application/json")

        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.load(response)
    except (OSError, HTTPException, ValueError):
        # OSError covers URLError, timeouts and connections reset mid-response.
        return None

    if not isinstance(data, dict):
        return None
    distributions = data.get("urls")
    if not isinstance(distributions, list):
        return None

    timestamps = []
    for distribution in distributions:
        if not isinstance(distribution, dict):
            continue
        upload_time = distribution.get("upload_time_iso_8601")
        if not isinstance(upload_time, str):
            continue
        try:
            timestamp = datetime.fromisoformat(upload_time.replace("Z", "+00:00"))
        except ValueError:
            continue
        if timestamp.tzinfo is not None:
            timestamps.append(timestamp)
    return (max if newest else min)(timestamps, default=None)


def check_minimum_release_age(
    base_commit: str, head_commit: str, lock_files: List[str]
) -> Tuple[bool, List[str]]:
    """
    Check if all changed packages meet the minimum release age.

    Returns:
        Tuple of (all_pass, list_of_violations)
    """
    now = datetime.now(timezone.utc)
    violations = []

    changed_packages = get_changed_packages(base_commit, head_commit, lock_files)

    for pkg_key, pkg_info in changed_packages.items():
        pkg_name = pkg_info["name"]
        pkg_version = pkg_info["version"]
        source = pkg_info.get("source", "unknown")

        invalid_upload_time = pkg_info.get("invalid_upload_time")
        if invalid_upload_time is not None:
            violations.append(
                f"{pkg_key} from {source}: malformed or timezone-less upload-time "
                f"{invalid_upload_time!r}; cannot verify {MINIMUM_RELEASE_AGE_DAYS}-day minimum "
                "release age"
            )
            continue

        # Prefer PyPI so lockfile upload-time metadata cannot bypass the policy alone.
        locked_upload_time = pkg_info.get("upload_time")
        if locked_upload_time is None:
            # Any distribution may be installed, so the newest one sets the age.
            upload_time = get_pypi_release_timestamp(pkg_name, pkg_version, newest=True)
        else:
            upload_time = get_pypi_release_timestamp(pkg_name, pkg_version)
        if upload_time is None:
            violations.append(
                f"{pkg_key} from {source}: release time could not be determined from PyPI; "
                f"cannot verify {MINIMUM_RELEASE_AGE_DAYS}-day minimum release age"
            )
            continue

        # A newer locked distribution must also meet the minimum age.
        if locked_upload_time is not None:
            upload_time = max(upload_time, locked_upload_time)

        age = now - upload_time

        if age < MINIMUM_RELEASE_AGE:
            age_hours = age.total_seconds() / 3600
            violations.append(
                f"{pkg_key} from {source}: uploaded {upload_time.isoformat()} "
                f"({age_hours:.1f}h ago), which is less than {MINIMUM_RELEASE_AGE_DAYS} days"
            )

    return len(violations) == 0, violations


def main():
    parser = argparse.ArgumentParser(description="Check lockfile minimum release age")
    parser.add_argument(
        "--base-commit",
        required=True,
        help="Base commit SHA to compare against",
    )
    parser.add_argument(
        "--head-commit",
        required=True,
        help="Head commit SHA to check",
    )
    # Gate filters bot authors before invoking the checker. Accept its legacy metadata flags.
    parser.add_argument("--pr-title", help=argparse.SUPPRESS)
    parser.add_argument("--pr-body", help=argparse.SUPPRESS)
    parser.add_argument(
        "--lock-files",
        nargs="+",
        default=["uv.lock", "requirements.lock"],
        help="Lock files to check",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose output",
    )

    args = parser.parse_args()

    # Check which lock files actually exist and are changed
    lock_files_to_check = []
    for lock_file in args.lock_files:
        if Path(lock_file).exists():
            lock_files_to_check.append(lock_file)

    if not lock_files_to_check:
        if args.verbose:
            print("No lock files found to check")
        sys.exit(0)

    # Compare from the merge base so base-branch lockfile changes the PR has not
    # merged in are not attributed to the PR (three-dot semantics).
    try:
        base_commit = resolve_merge_base(args.base_commit, args.head_commit)
    except GitError as exc:
        print(f"::error::{exc}", file=sys.stderr)
        sys.exit(1)

    # Check if lock files are actually changed
    lock_files_changed = False
    for lock_file in lock_files_to_check:
        try:
            result = _run_git(
                ["diff", "--name-only", base_commit, args.head_commit, "--", lock_file]
            )
        except GitError as exc:
            print(f"::error::{exc}", file=sys.stderr)
            sys.exit(1)
        if result.returncode != 0:
            print(
                f"::error::git diff failed for {lock_file}: {result.stderr.strip()}",
                file=sys.stderr,
            )
            sys.exit(1)
        if lock_file in result.stdout.splitlines():
            lock_files_changed = True
            break

    if not lock_files_changed:
        if args.verbose:
            print("Lock files not changed, skipping check")
        sys.exit(0)

    # Perform the check
    try:
        all_pass, violations = check_minimum_release_age(
            base_commit, args.head_commit, lock_files_to_check
        )
    except GitError as exc:
        print(f"::error::{exc}", file=sys.stderr)
        sys.exit(1)

    if all_pass:
        if args.verbose:
            print("All packages meet minimum release age requirement")
        sys.exit(0)
    else:
        for violation in violations:
            print(f"::error::{violation}", file=sys.stderr)
        print(
            f"::error::Found {len(violations)} package(s) that violate "
            f"the {MINIMUM_RELEASE_AGE_DAYS}-day minimum release age policy",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
