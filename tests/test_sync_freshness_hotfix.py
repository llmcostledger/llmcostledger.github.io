"""Regression tests for the sync freshness reconciliation hotfix.

Three defects are pinned here, each first reproduced against the
pre-hotfix tree (see the LCL-FINAL-HOTFIX handoff):

1. A successful status-only commit (fresh sync date, unchanged pricing
   and snapshot id) never triggered a Pages deployment.
2. Deployment reconciliation compared only the snapshot id, so a
   deployed API with a matching id but a stale sync status record was
   treated as current.
3. Two dispatch sites existed, and the pre-sync recovery dispatch could
   fail the job before the pricing sync ran.

The fix is a single post-commit decision in daily_sync.yml backed by
scripts/deploy_reconcile.py, which compares the committed snapshot id
AND the complete committed sync status record against the live
latest.json. These tests exercise the helper's decision logic directly
and pin the workflow structure that routes every case through it.
"""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HELPER_PATH = ROOT / "scripts" / "deploy_reconcile.py"
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "daily_sync.yml"

spec = importlib.util.spec_from_file_location("deploy_reconcile", HELPER_PATH)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)

STATUS = {
    "last_success_date": "2026-12-08",
    "live_snapshot_id": "snap-1",
    "outcome": "unchanged",
    "quarantined_models": ["gpt-oss-20b"],
    "quarantined_field_count": 1,
}


def payload(snapshot_id="snap-1", status=STATUS):
    body = {"snapshot": {"snapshot_id": snapshot_id}}
    if status is not None:
        body["sync_status"] = status
    return body


# ---------------------------------------------------------------------------
# Decision logic: the helper compares snapshot id and the full record
# ---------------------------------------------------------------------------


def test_changed_pricing_data_means_stale():
    # A pricing change rotates the snapshot, so the deployed id lags.
    assert helper.decide("snap-2", STATUS, payload("snap-1")) == "stale"


def test_new_sync_date_with_unchanged_pricing_means_stale():
    # The status-only case from defect 1: same snapshot, fresher record.
    older = dict(STATUS, last_success_date="2026-12-07")
    assert helper.decide("snap-1", STATUS, payload(status=older)) == "stale"


def test_completely_unchanged_means_current():
    assert helper.decide("snap-1", STATUS, payload()) == "current"
    # Key order in the deployed record is not a difference.
    reordered = dict(reversed(list(STATUS.items())))
    assert helper.decide("snap-1", STATUS, payload(status=reordered)) == "current"


def test_matching_id_but_stale_deployed_status_means_stale():
    # Defect 2: the old logic returned "current" for exactly this input.
    stale = dict(STATUS, outcome="changed", quarantined_field_count=0)
    assert helper.decide("snap-1", STATUS, payload(status=stale)) == "stale"


def test_missing_deployed_status_record_means_stale():
    assert helper.decide("snap-1", STATUS, payload(status=None)) == "stale"


def test_status_comparison_uses_the_full_record():
    extra = dict(STATUS, unexpected="key")
    assert helper.decide("snap-1", STATUS, payload(status=extra)) == "stale"
    missing = {k: v for k, v in STATUS.items() if k != "outcome"}
    assert helper.decide("snap-1", STATUS, payload(status=missing)) == "stale"


def test_no_committed_record_falls_back_to_the_snapshot_id():
    assert helper.decide("snap-1", None, payload()) == "current"
    assert helper.decide("snap-1", None, payload(status=None)) == "current"
    assert helper.decide("snap-2", None, payload("snap-1")) == "stale"


def test_malformed_or_unavailable_live_api_means_unknown():
    assert helper.decide("snap-1", STATUS, None) == "unknown"
    assert helper.decide("snap-1", STATUS, ["not", "an", "object"]) == "unknown"
    assert helper.decide("snap-1", STATUS, {}) == "unknown"
    assert helper.decide("snap-1", STATUS, {"snapshot": {"snapshot_id": 5}}) == "unknown"
    # A present but wrong-shaped status record cannot be compared.
    assert helper.decide("snap-1", STATUS, payload(status="garbage")) == "unknown"


def test_fetch_failures_mean_unknown_not_stale():
    def broken_transport(url, max_bytes, timeout_s):
        raise OSError("network down")

    assert helper.fetch_payload("https://example.test/x", transport=broken_transport) is None
    not_json = lambda url, max_bytes, timeout_s: b"<html>not json</html>"
    assert helper.fetch_payload("https://example.test/x", transport=not_json) is None
    oversized = lambda url, max_bytes, timeout_s: b"x" * (max_bytes + 1)
    assert helper.fetch_payload("https://example.test/x", transport=oversized, max_bytes=8) is None


# ---------------------------------------------------------------------------
# The helper as the workflow runs it
# ---------------------------------------------------------------------------


def _write_committed(tmp_path, status=STATUS):
    snapshot_path = tmp_path / "latest_snapshot.json"
    snapshot_path.write_text(json.dumps({"snapshot_id": "snap-1"}), encoding="utf-8")
    status_path = tmp_path / "sync_status.json"
    if status is not None:
        status_path.write_text(json.dumps(status), encoding="utf-8")
    return snapshot_path, status_path


def test_helper_main_reports_stale_for_a_status_only_update(tmp_path, capsys):
    snapshot_path, status_path = _write_committed(tmp_path)
    deployed = payload(status=dict(STATUS, last_success_date="2026-12-07"))
    transport = lambda url, max_bytes, timeout_s: json.dumps(deployed).encode()
    rc = helper.main(
        ["--snapshot", str(snapshot_path), "--sync-status", str(status_path)],
        transport=transport,
    )
    assert rc == 0
    assert capsys.readouterr().out.strip() == "stale"


def test_helper_main_reports_current_and_unknown(tmp_path, capsys):
    snapshot_path, status_path = _write_committed(tmp_path)
    transport = lambda url, max_bytes, timeout_s: json.dumps(payload()).encode()
    rc = helper.main(
        ["--snapshot", str(snapshot_path), "--sync-status", str(status_path)],
        transport=transport,
    )
    assert rc == 0
    assert capsys.readouterr().out.strip() == "current"

    def broken(url, max_bytes, timeout_s):
        raise OSError("network down")

    rc = helper.main(
        ["--snapshot", str(snapshot_path), "--sync-status", str(status_path)],
        transport=broken,
    )
    assert rc == 0
    assert capsys.readouterr().out.strip() == "unknown"


def test_helper_main_json_report_and_local_input_errors(tmp_path, capsys):
    snapshot_path, status_path = _write_committed(tmp_path)
    transport = lambda url, max_bytes, timeout_s: json.dumps(payload()).encode()
    rc = helper.main(
        ["--snapshot", str(snapshot_path), "--sync-status", str(status_path), "--json"],
        transport=transport,
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["state"] == "current"
    assert report["committed_sync_status"] == STATUS
    assert report["deployed_sync_status"] == STATUS

    # A missing committed snapshot is a local error, not "unknown".
    rc = helper.main(["--snapshot", str(tmp_path / "absent.json")], transport=transport)
    assert rc == 2

    # A malformed committed status file is a local error too.
    status_path.write_text("{not json", encoding="utf-8")
    rc = helper.main(
        ["--snapshot", str(snapshot_path), "--sync-status", str(status_path)],
        transport=transport,
    )
    assert rc == 2


# ---------------------------------------------------------------------------
# Workflow structure: one decision, after the commit, on every success
# ---------------------------------------------------------------------------


def _workflow():
    return WORKFLOW_PATH.read_text(encoding="utf-8")


def _step_block(workflow, name):
    start = workflow.index(f"- name: {name}")
    nxt = workflow.find("\n      - name:", start + 1)
    return workflow[start:] if nxt == -1 else workflow[start:nxt]


def test_workflow_has_a_single_dispatch_site():
    # Defect 3: recovery and post-commit dispatch are one decision now.
    assert _workflow().count("gh workflow run deploy_pages.yml") == 1


def test_workflow_recovery_dispatch_cannot_block_the_sync():
    workflow = _workflow()
    assert "- name: Reconcile the deployed site" not in workflow
    sync_at = workflow.index("- name: Run the dual-source sync")
    dispatch_at = workflow.index("gh workflow run deploy_pages.yml")
    assert dispatch_at > sync_at


def test_ensure_step_runs_on_every_successful_sync():
    # Covers "previous deploy failed, this run changed nothing": the
    # step is gated on the sync outcome alone, not on this run having
    # committed, so recovery happens even on an unchanged day.
    workflow = _workflow()
    block = _step_block(workflow, "Ensure the deployed site matches the committed state")
    assert "if: steps.sync.outcome == 'success'" in block
    assert "steps.commit.outputs" not in block
    assert "steps.sync.outputs.changed" not in block
    commit_at = workflow.index("- name: Commit the accepted snapshot")
    ensure_at = workflow.index("- name: Ensure the deployed site matches the committed state")
    assert ensure_at > commit_at


def test_ensure_step_uses_the_helper_with_a_bounded_retry():
    block = _step_block(
        _workflow(), "Ensure the deployed site matches the committed state"
    )
    assert "scripts/deploy_reconcile.py" in block
    assert '--sync-status sync_status.json' in block
    # Only a proven mismatch dispatches; unknown and current do not.
    assert 'if [ "$state" != "stale" ]' in block
    # Bounded retry with a visible failure on exhaustion.
    assert "for attempt in 1 2" in block
    assert "deploy dispatch attempt $attempt failed" in block
    assert block.rstrip().endswith("exit 1")


def test_status_only_commits_still_happen_and_rotation_is_untouched():
    workflow = _workflow()
    commit = _step_block(workflow, "Commit the accepted snapshot")
    assert "steps.sync.outputs.changed == 'true'" in commit
    assert "steps.sync.outputs.status_changed == 'true'" in commit
    rotate = _step_block(workflow, "Rotate the snapshot files")
    # Snapshot files rotate only when the snapshot itself changed; a
    # status-only update leaves latest/previous exactly as they were.
    assert 'if [ "$SNAPSHOT_CHANGED" = "true" ]' in rotate


def test_feed_failure_publishes_no_candidate():
    workflow = _workflow()
    # Rotation, commit and deploy decisions are all downstream of the
    # sync step's outputs/outcome, which a failed sync never produces.
    rotate = _step_block(workflow, "Rotate the snapshot files")
    commit = _step_block(workflow, "Commit the accepted snapshot")
    assert any("if:" in ln and "steps.sync.outputs" in ln for ln in rotate.splitlines()[:4])
    assert any("if:" in ln and "steps.sync.outputs" in ln for ln in commit.splitlines()[:4])
    verify = _step_block(workflow, "Verify the candidate snapshot")
    assert "steps.sync.outcome == 'success'" in verify


def test_dead_mans_switch_is_preserved():
    workflow = _workflow()
    assert 'ALERT_THRESHOLD: "3"' in workflow
    block = _step_block(workflow, "Dead-Man's Switch")
    assert "if: always()" in block
    assert "consecutive failures" in block


# ---------------------------------------------------------------------------
# The built site: the record the helper compares is the record it serves
# ---------------------------------------------------------------------------


def test_built_latest_json_matches_the_committed_state(tmp_path):
    # The helper's full-record comparison is sound only because the
    # site builder copies the committed record into latest.json
    # verbatim. Build the real site from the seed snapshot plus a
    # status record and compare the way the workflow does.
    from llmcostledger import cli, sdk
    from llmcostledger.sources import snapshot_to_dict

    seed = sdk.load_seed_snapshot()
    status = dict(STATUS, live_snapshot_id=seed.snapshot_id)
    snapshot_path = tmp_path / "latest_snapshot.json"
    snapshot_path.write_text(json.dumps(snapshot_to_dict(seed)), encoding="utf-8")
    status_path = tmp_path / "sync_status.json"
    status_path.write_text(json.dumps(status), encoding="utf-8")
    out_dir = tmp_path / "site"
    rc = cli.main(
        [
            "build-site",
            "--output",
            str(out_dir),
            "--snapshot",
            str(snapshot_path),
            "--sync-status",
            str(status_path),
        ]
    )
    assert rc == 0
    deployed = json.loads((out_dir / "api" / "v1" / "latest.json").read_text(encoding="utf-8"))
    assert helper.decide(seed.snapshot_id, status, deployed) == "current"
    # And a built payload whose record was left behind by one day is
    # exactly the stale case the consolidated step must catch.
    deployed["sync_status"] = dict(status, last_success_date="2026-12-07")
    assert helper.decide(seed.snapshot_id, status, deployed) == "stale"
