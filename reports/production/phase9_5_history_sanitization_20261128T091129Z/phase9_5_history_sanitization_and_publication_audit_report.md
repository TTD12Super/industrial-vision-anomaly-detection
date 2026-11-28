# Phase 9.5 — Targeted Unpublished History Sanitization and Publication Audit

**Run:** `20261128T091129Z`
**Result:** Sanitization of the authorized notebook finding completed. Publication readiness is **BLOCKED** by a separate, out-of-scope home-directory path finding in an outgoing evaluation protocol blob.

## Scope and preservation

- Reconstructed only the unpublished local checkpoint and merge commits to replace absolute-path text in `notebooks/02_first_model.ipynb` outputs with `[local path omitted]`.
- Preserved all 75 commits from reviewed `origin/develop` and the original published `origin/lam-khang` base.
- Did not alter published develop history, production artifacts, model code, datasets, MongoDB data, or historical reports.
- No push, inference, training, or database operation was performed.
- Original backup worktree remains on `backup/lam-khang-original-20261128` at `8454a02e8e5a78f19201bc2bffb8a5e93e7ad91e`; its status was 154 collapsed porcelain entries / 536 with all untracked paths expanded. The original worktree was not modified.
- The existing external backup was not modified and its ACL was not changed. Exact-byte verification of the backup index remains unavailable because of the previously reported ACL restriction.

## Notebook privacy finding and reconstruction

The affected value appeared only in notebook output text; source and metadata had no matching paths. The merge notebook contained six matches and the checkpoint notebook contained five. The replacements preserve valid notebook JSON and all parsed content except those output string values.

| Commit | Original | Replacement | Original tree | Replacement tree | Tree delta |
|---|---|---|---|---|---|
| Local checkpoint | `95fb62acd7b923924aab70afbed20f5fa9e3f068` | `82776b528292af9af4f52473f7b3b15734b83d65` | `8454a02e8e5a78f19201bc2bffb8a5e93e7ad91e` | `18038982caa60f35fe6382c774f6894f7e8aace5` | `M notebooks/02_first_model.ipynb` only |
| Integration merge | `28636093db128ddc638ddef90fbfa25c0cbd2df0` | `f5b88bc4ae48778a174c8ea5518dac58e327746a` | `8454a02e8e5a78f19201bc2bffb8a5e93e7ad91e` | `c4be956495e195596fcb0a30fff9792a57bc8def` | `M notebooks/02_first_model.ipynb` only |

The replacement checkpoint parent is the original published `lam-khang` commit. The replacement merge parents are the replacement checkpoint and reviewed develop commit `94fcec449180f5f9f62953b47f635d159b72f77e`. Both ancestry checks pass. The old unsanitized merge/checkpoint are not ancestors of the replacement branch. The original merge remains recoverable through local-only refs `recovery/lam-khang-unsanitized-20261128` and `recovery/lam-khang-before-sanitized-adoption-20261128`; the flawed first draft is preserved as `sanitization/lam-khang-privacy-20261128` and was not adopted.

The old merge-only notebook blob `8d2a80d2b2ed0ba9e4ebdba5e54bdc06b58b57a7` is unreachable from the publication branch. The checkpoint's original blob `55cad0c1fad3af541e5872dcbfc7dbb3f3e63fe3` is already reachable from published `origin/lam-khang`; removing it would require rewriting published history and was not attempted. Replacement notebook blobs `7ed39bac831e096df475d0f2fbfd30b97abdd443` and `40588fae6df338ca6fcf3e2b32f1d23cf36cb8f0` contain zero matching home-path tokens and parse as valid notebook JSON.

The first draft was rejected before adoption because its raw substitution consumed escaped newline characters. The corrected reconstruction passed independent parsed-JSON equality checks before commit creation. Its commit/tree delta is limited to the authorized notebook output substitutions.

## Additional outgoing-history finding — publication blocker

A separate new outgoing blob was detected at `reports/production/phase5_product_classification_evaluation_20261126T174500Z/evaluation_protocol.json` (blob `b833052f075b528faf15e1f35661d82a2c08dffd`). It contains two occurrences of one distinct Windows user-home-style absolute path. A digest-only comparison confirms this is not the notebook value. The path is not treated as a credential. The user-home component does not match the current audit host account, so the path may identify another machine/user environment; its owner and intended publication status are unknown.

The authorization was limited to the notebook finding. This report does not change that protocol file. Human review and separate authorization are required before removing or retaining this second path for publication. Because the blob is unique to the outgoing local history, **do not push `lam-khang` until this finding is resolved**.

The outgoing scan found 30 path-bearing blobs: 29 are already reachable from reviewed `origin/develop`, and one is the separate local protocol finding above. The 29 upstream findings are preserved; no claim is made that all published repository history is free of machine-specific paths.

## Outgoing Git object audit

At the audit point after the bytecode cleanup commit and before this report commit:

- `origin/lam-khang` was an ancestor; local branch was 78 commits ahead and 0 behind.
- `origin/develop` remained at the reviewed SHA; 75 develop commits were ahead of the original published `lam-khang` base.
- 900 unique outgoing Git objects included 455 blobs; 72 unique blobs were absent from both known remote branch histories.
- No tested private-key, GitHub-token, AWS-key, credentialed-MongoDB-URI, or quoted secret-assignment patterns matched.
- No outgoing blob was at least 10 MiB. Largest blob: 5,935,895 bytes. Total unique outgoing blob payload: 114,395,988 bytes.
- These are pattern-based checks, not a guarantee that every form of sensitive data has been detected.

## Bytecode cleanup and ignore rules

Commit `c880e10c70f3c8c4d6d092fa44e795cfde9a3722` removes 56 explicitly enumerated tracked `.pyc` paths from Git tracking. All 56 corresponding local files remained present after `git rm --cached`; no source file was removed. Fifty-five files were under `__pycache__`; one legacy `.pyc` was at `backend/__init__.pyc`. The legacy file had a non-current Python magic/header and did not load as a Python 3.13 marshal code object, but its tracked `.pyc` format and generated-bytecode location justified its explicit removal.

`.gitignore` now covers Python bytecode, pytest caches, virtual environments, local `.env.*` overrides (while allowing `.env.example`), and local secret directories. Existing rules already ignore datasets, production artifacts, prediction artifacts, and `__pycache__`. Reports remain reviewable and are not broadly ignored. Ignore checks confirmed the examples are ignored and `.env.example` remains trackable.

The two pre-existing untracked evidence reports remain local-only and unchanged:

- Phase 7 manual E2 report SHA-256: `cb4dabb028b9dfad0b86b6b118b12654a2523b1ce7a81bfb36f5d2fe04ebd113`
- Phase 9.3 documentation report SHA-256: `c0309117471869b3cc035a1de9260feee0f7c45ef2cb94c015a93b9d4f420f7a`

The committed documentation had source-report references absent from the publication tree. A minimal correction to `docs/evaluation-results.md` replaced those references with explicit local-only notes while retaining the self-contained historical summaries and the tracked Phase 7.1 report reference. All 48 internal Markdown links across the ten handover documents resolve against the committed tree. The two pre-existing untracked reports remain local-only and are not staged or committed.

## Frozen candidate and startup checks

Read-only checks used the existing Python 3.13.15 runtime, `PYTHONDONTWRITEBYTECODE=1`, and `MVTEC_PIPELINE_ARTIFACT_DIR` explicitly set to the existing frozen candidate in the original checkout. Commands run:

```powershell
.\scripts\start_backend.ps1 -CheckOnly
.\scripts\start_frontend.ps1 -CheckOnly
.\scripts\start_backend.ps1 -CheckOnly -FullVerify
```

Results: backend preflight PASS, frontend preflight PASS (`localhost:5173`), full SHA-256 verification PASS (manifest `3ad11213e92beaef35ab7d384dc2edb9cea4eb18732ce9b9a9255bd907f5218d`, 43/43 files, 2,828,849,670 bytes), and pinned DINOv2 repository/checkpoint cache present. No model was initialized and no inference was run. These checks were run after sanitized adoption and after the bytecode cleanup commit.

`git diff --check` passed. The current branch has no tracked or staged modifications; only the two preserved evidence directories are untracked. No code test suite was rerun because the only tracked cleanup was `.gitignore` plus Git-index removal of bytecode.

## Manual verification evidence

The user reports that Inspectra started and worked after explicitly setting `MVTEC_PIPELINE_ARTIFACT_DIR` to the existing frozen candidate. This is **USER-REPORTED**; no individual inference outputs, screenshots, or database records were independently verified in this phase. Historical Phase 7/7.1 and Phase 9.4 evidence remains PARTIAL. No live system test was repeated.

## Git state and publication decision

- Official local branch: `lam-khang` at `c880e10c70f3c8c4d6d092fa44e795cfde9a3722` before this report commit; upstream: `origin/lam-khang`.
- Reviewed develop commit remains an ancestor. No unresolved merge conflicts were observed.
- Original worktree, external backup, and local recovery refs remain preserved.
- Current branch is eligible for a normal fast-forward update relative to `origin/lam-khang` by ancestry, but publication readiness is BLOCKED by the separate outgoing path finding.
- Intended push command after human review and resolution: `git push origin lam-khang`. It was not run.

## Commands and checks performed

Read-only Git checks included `git status`, `git worktree list --porcelain`, `git rev-parse`, `git log`/`git rev-list`, `git merge-base --is-ancestor`, `git diff-tree`, `git diff --check`, `git ls-files`, `git check-ignore`, `git cat-file`, and `git fetch origin`. Reconstruction used `git read-tree`, `git hash-object -w`, `git update-index` with a temporary index, `git write-tree`, and `git commit-tree`; only two local commits were reconstructed. Adoption used local branch renames and checkout; no reset, clean, stash, push, or published-history rewrite was used.

No test data, production candidate, source dataset, MongoDB record, or historical report was modified.
