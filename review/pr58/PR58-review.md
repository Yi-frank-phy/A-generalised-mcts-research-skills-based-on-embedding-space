# DTE PR 58 review and reproduction

Please keep the one-action controller in [134d26c](https://github.com/Yi-frank-phy/A-generalised-mcts-research-skills-based-on-embedding-space/pull/58). Fix the two issues below before release. Preserve the three canonical transition fields, continuous proper volume, parent-centred realized return, U = V + SD and explicit selection quantiles. Keep mathematical review out of eligibility, reward and selection. Return the proposed changes and evidence in Simplified Chinese.

## 1. Existing App runs cannot resume

I wrote four independent App runs with each of 185ca07 and e984268. Their states cover initialization, an outstanding first grant, one accepted child, and an outstanding second grant. The original versions loaded all eight. The unmodified PR failed all eight at [initial snapshot validation](https://github.com/Yi-frank-phy/A-generalised-mcts-research-skills-based-on-embedding-space/blob/134d26ca56226c22c9c42fd5685651577beb774a/src/dte_backend/app_state_validation.py#L509-L510) with `persisted initial node snapshot disagrees with its immutable hash`. Observability returned partial state with the same validation error.

The original serialized initial_nodes match the stored hash. Current SearchNode parsing adds executed_parent_id and execution_parent_recorded before hashing. Removing just those additions reproduces the old rows exactly. The existing legacy test starts with a new run and removes selected fields, leaving the new node representation intact.

The candidate upgrade.patch verifies the old snapshot before converting the digest in memory. Keep rejection of changed content. Verify both the regular loader and observability. Preserve the recorded batch compatibility policy for existing runs. Explicitly distinguish it from the one-action default for new runs. Test that reading preserves the state file, outstanding grants resume with the same attempt ID, and a further commit survives reload exactly once. Add permanent cross-version fixtures to CI. Older formats and deployed hook sessions require separate coverage.

## 2. Standalone checkpoint callbacks share mutable history

[runner.py](https://github.com/Yi-frank-phy/A-generalised-mcts-research-skills-based-on-embedding-space/blob/134d26ca56226c22c9c42fd5685651577beb774a/src/dte_backend/runner.py#L139-L156) copies the list while sharing the records and nested snapshots. In a two-step offline run, editing the exported child description in a callback changed the next measured return from 71.745858 to 70.551736. This requires a writing callback. It does not establish spontaneous corruption in the App. The candidate checkpoint.patch deep-copies execution records for the callback. It does not isolate every other mutable RunResult field.

## Reproduce

Export the contents of review/pr58 from this handoff commit into a directory named review beside three independent LF checkouts of the repository. Keep this handoff directory out of the production tree. Use the repository test dependencies. Run each command from the checkout indicated. Use fresh fixture directory names for another run. The tests operate on temporary local data only.

From the #56 checkout at 185ca07cf06306cb3f320b28bf9eb8523f30533c run

```sh
python -B -X utf8 ../review/check_upgrade58.py generate ../runs56
```

From the #57 checkout at e98426869adb9c18dfb38fcf0fb045743dde2b06 run

```sh
python -B -X utf8 ../review/check_upgrade58.py generate ../runs57
```

From the #58 checkout at 134d26ca56226c22c9c42fd5685651577beb774a run each of the following both before and after the candidate patches. The first three commands should fail before and pass after. The five original feedback checks should pass on both.

```sh
python -B -X utf8 ../review/check_upgrade58.py check ../runs56
python -B -X utf8 ../review/check_upgrade58.py check ../runs57
python -B -X utf8 ../review/check_checkpoint58.py
python -B -m pytest -q -p no:cacheprovider ../review/test_dte_feedback.py
```

On a disposable LF checkout apply the candidates with

```sh
git -c core.autocrlf=false apply --check ../review/upgrade.patch ../review/checkpoint.patch
git -c core.autocrlf=false apply ../review/upgrade.patch ../review/checkpoint.patch
python -B scripts/generate_bundle_manifest.py
python -B -c "from shutil import copyfile; copyfile('bundle-manifest.json','deploy/managed-template/bundle-manifest.json')"
python -B scripts/generate_bundle_manifest.py --verify
python -B -m pytest -q -p no:cacheprovider ../review/test_dte_feedback.py ../review/check_checkpoint58.py tests/test_one_action_feedback_acceptance.py tests/test_app_driver.py tests/test_observability.py tests/test_app_post_merge_regressions.py tests/test_app_submit_guard.py tests/test_new_release_physics.py tests/test_math_engine.py tests/test_runner.py tests/test_schema.py tests/test_control_timing.py tests/test_controller_optimization_equivalence.py
```

The selected local suite passed 160 tests with both patches and regenerated manifests. The [eight upstream CI jobs](https://github.com/Yi-frank-phy/A-generalised-mcts-research-skills-based-on-embedding-space/actions/runs/50591120846) apply only to the original PR. An independent private replay held the first action fixed on 12 tasks. All 24 second grants at quantiles 0.125 and 0.875 used a refreshed frontier, one realized return and independently checked probabilities. Ten tasks switched parent across quantiles. This measures control behavior, without claiming better research outcomes.

## Integrate #57 separately

Both branches start at 185ca07. A local three-way merge reported conflicts in runner.py, episode_commit.py and the two bundle manifests. Preserve one pinned initial atlas, validate content before atomic insertion, retain the execution snapshots and transaction-local SQLite rollback. Regenerate both manifests after resolving source conflicts. Run `python -B -m pytest -q -p no:cacheprovider ../review/review56_cases.py ../review/review57_cases.py` against the integrated revision and run full CI. The latter uses the test helper from #57. Reject unmistakable filler such as `TODO。`, `待补充`, `……` and `[TODO].` in required fields. Make advisory codes observable without affecting eligibility or scores. Preserve substantive negative results and Chinese prose. The current PR 58 alone still fails the two TODO tests and the interleaved writer test from the PR 56 review. No merge, installation or live migration has been performed.


Prepared and submitted by OpenAI Codex. No human review is claimed.
