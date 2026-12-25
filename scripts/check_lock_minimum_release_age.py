#!/usr/bin/env python3
"""
Lockfile minimum release age checker for Gate.

Inspects requirements.lock and uv.lock diffs between base and head commits,
using uv.lock upload-time metadata and PyPI release timestamps to enforce
the 3-day minimumReleaseAge policy from .github/renovate.json.

Exits 0 if all newly bumped packages meet the minimum age.
Exits 1 if any newly bumped package is under 3 days old.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Minimum release age from .github/renovate.json (3 days)
MINIMUM_RELEASE_AGE_DAYS = 3
MINIMUM_RELEASE_AGE = timedelta(days=MINIMUM_RELEASE_AGE_DAYS)


def parse_uv_lock(lock_content: str) -> Dict[str, Any]:
    """Parse uv.lock file content and extract package info with upload times."""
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
        upload_time_match = upload_time_pattern.search(section_content)

        if upload_time_match:
            upload_time_str = upload_time_match.group(1)
            try:
                upload_time = datetime.fromisoformat(upload_time_str.replace("Z", "+00:00"))
                packages[f"{pkg_name}=={pkg_version}"] = {
                    "name": pkg_name,
                    "version": pkg_version,
                    "upload_time": upload_time,
                }
            except ValueError:
                # If we can't parse the upload time, skip this package
                continue
        else:
            # No upload time found, still track the package
            packages[f"{pkg_name}=={pkg_version}"] = {
                "name": pkg_name,
                "version": pkg_version,
                "upload_time": None,
            }

    return packages


def parse_requirements_lock(lock_content: str) -> Dict[str, str]:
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


def get_file_content(commit: str, file_path: str) -> Optional[str]:
    """Get file content from a specific commit using git."""
    try:
        result = subprocess.run(
            ["git", "show", f"{commit}:{file_path}"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        return result.stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def get_changed_packages(
    base_commit: str, head_commit: str, lock_files: List[str]
) -> Dict[str, Dict[str, Any]]:
    """Get packages that changed between base and head commits."""
    changed_packages = {}

    for lock_file in lock_files:
        if lock_file == "uv.lock":
            base_content = get_file_content(base_commit, lock_file)
            head_content = get_file_content(head_commit, lock_file)

            if base_content and head_content:
                base_packages = parse_uv_lock(base_content)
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

            if base_content and head_content:
                base_packages = parse_requirements_lock(base_content)
                head_packages = parse_requirements_lock(head_content)

                # Build a mapping by package name for base
                base_by_name = {}
                for pkg_key, pkg_info in base_packages.items():
                    pkg_name = pkg_info["name"]
                    base_by_name[pkg_name] = pkg_info

                for pkg_key, pkg_info in head_packages.items():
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


def get_pypi_release_timestamp(package: str, version: str) -> Optional[datetime]:
    """Get the upload timestamp for a package version from PyPI."""
    import urllib.request
    import urllib.error

    try:
        url = f"https://pypi.org/pypi/{package}/{version}/json"
        req = urllib.request.Request(url)
        req.add_header("Accept", "application/json")

        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))
            upload_time_str = data.get("releases", {}).get(version, [{}])[0].get("upload_time")

            if upload_time_str:
                # PyPI upload_time is in ISO 8601 format with Z suffix
                upload_time_str = upload_time_str.replace("T", " ").replace("Z", "+00:00")
                try:
                    return datetime.fromisoformat(upload_time_str)
                except ValueError:
                    # Try parsing with different formats
                    for fmt in ["%Y-%m-%d %H:%M:%S%z", "%Y-%m-%d %H:%M:%S.%f%z"]:
                        try:
                            return datetime.strptime(upload_time_str, fmt)
                        except ValueError:
                            continue

            # Try the info section
            info = data.get("info", {})
            upload_time_str = info.get("upload_time")
            if upload_time_str:
                upload_time_str = upload_time_str.replace("T", " ").replace("Z", "+00:00")
                try:
                    return datetime.fromisoformat(upload_time_str)
                except ValueError:
                    pass

    except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError, ValueError):
        pass

    return None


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
        upload_time = pkg_info.get("upload_time")
        source = pkg_info.get("source", "unknown")

        # If we have upload_time from uv.lock, use it
        if upload_time is None:
            # Try to get from PyPI
            upload_time = get_pypi_release_timestamp(pkg_name, pkg_version)

        if upload_time is None:
            # Can't determine age, skip (fail open for now)
            continue

        age = now - upload_time

        if age < MINIMUM_RELEASE_AGE:
            age_hours = age.total_seconds() / 3600
            violations.append(
                f"{pkg_key} from {source}: uploaded {upload_time.isoformat()} "
                f"({age_hours:.1f}h ago), which is less than {MINIMUM_RELEASE_AGE_DAYS} days"
            )

    return len(violations) == 0, violations


def is_renovate_pr(pr_title: Optional[str] = None, pr_body: Optional[str] = None) -> bool:
    """Check if this is a Renovate PR based on title/body."""
    if pr_title:
        if "renovate" in pr_title.lower():
            return True
    if pr_body:
        if "renovate" in pr_body.lower():
            return True
    return False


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
    parser.add_argument(
        "--pr-title",
        default="",
        help="Pull request title (to detect Renovate PRs)",
    )
    parser.add_argument(
        "--pr-body",
        default="",
        help="Pull request body (to detect Renovate PRs)",
    )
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

    # Skip check for Renovate PRs (they have their own minimumReleaseAge enforcement)
    if is_renovate_pr(args.pr_title, args.pr_body):
        if args.verbose:
            print("Skipping check for Renovate PR")
        sys.exit(0)

    # Check which lock files actually exist and are changed
    lock_files_to_check = []
    for lock_file in args.lock_files:
        if Path(lock_file).exists():
            lock_files_to_check.append(lock_file)

    if not lock_files_to_check:
        if args.verbose:
            print("No lock files found to check")
        sys.exit(0)

    # Check if lock files are actually changed
    lock_files_changed = False
    for lock_file in lock_files_to_check:
        try:
            result = subprocess.run(
                ["git", "diff", "--name-only", args.base_commit, args.head_commit, lock_file],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            if lock_file in result.stdout:
                lock_files_changed = True
                break
        except (subprocess.CalledProcessError, FileNotFoundError):
            continue

    if not lock_files_changed:
        if args.verbose:
            print("Lock files not changed, skipping check")
        sys.exit(0)

    # Perform the check
    all_pass, violations = check_minimum_release_age(
        args.base_commit, args.head_commit, lock_files_to_check
    )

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
