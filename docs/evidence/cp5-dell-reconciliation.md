# CP5 Dell reconciliation for issue #165

[Issue #165](https://github.com/dhar174/intelligent_data_detective/issues/165) remains open. This branch combines the reviewed Dell implementation with current main and restores offline verification. The two live runs remain historical evidence for their exact revision only. See [the historical proof report](runs/cp5-6855379/README.md) and its [sanitized receipts](runs/cp5-6855379/receipts.md).

## Revisions and preserved work

- Exact main fetched before reconciliation is 3133d1d9ba80593a5ea7c36f2cf75d1012d51696. It includes merged [#225](https://github.com/dhar174/intelligent_data_detective/pull/225), [#226](https://github.com/dhar174/intelligent_data_detective/pull/226), and [#227](https://github.com/dhar174/intelligent_data_detective/pull/227), plus the security-policy changes.
- Dell live proof is 685537951665a0fbc18f4c3c1247d43a603c06f6 with tree ffd3e137df72f5e5d7b57bda0471589f85bd7b17. Its local tag and detached source snapshot were verified and preserved.
- The common ancestor is f73b46ed4a9be1a734226e6236a69da9aa68ab14. Ancestry, remote reachability, git cherry and range-diff identify six Dell commits whose patches are absent from current main and other fetched remote branches. The port keeps the current main tree and applies only the Dell deltas. The notebook was regenerated from the patched transformation.

### Dell audit disposition before changes

| Classification | Items | Disposition |
| --- | --- | --- |
| Already merged | Local main at f73b46e, model-migration ref at f1bd37a and budget-guard ref at 01d8e99 | All reachable from main through #226. Preserve these refs. |
| Covered by existing PR | Separate #167 checkout at 24a81ff and its local main at 0ff2677 | Main already contains the head of #227. The checkout belongs to that separate task and remains untouched. No open PR covers the six Dell commits. |
| Committed locally, unpublished before reconciliation | The checked-out Dell branch at 6855379 and six commits efc2177, a013799, 71da4c9, 6cb4da2, a12585c and 6855379 | Port the needed sources and tests onto current main. Preserve the original branch and both local proof tags. |
| Uncommitted regression work | Detached scanner-diag scratch checkout at 6855379 with only idd_proof.py modified | Reproduce the local import correction in the new branch and leave the scratch worktree intact. |
| Sanitized evidence | Two untracked Markdown drafts under docs/evidence/runs/cp5-6855379 in the original checkout | Copy and verify a sanitized version on the new branch. Keep the original drafts intact. |
| Restricted historical evidence | Campaign and attempt directories, raw console and notebooks, checkpoint databases, provider payloads, and private replay and budget logs | Preserve read-only. Publish only selected metadata, file hashes, outcomes and review findings. |
| Historical or superseded | Detached snapshots source-v2, source-f73b46e, source-f1bd37a, source-1311c09, source-29e94cc, source-fef4c44 and source-b31b6de | Exact historical source snapshots for work now reachable from main. Keep local. |
| Proof-line snapshots | Detached source-efc2177, source-a013799, source-71da4c9, source-6cb4da2, source-a12585c and source-6855379 | These preserve the six unpublished source trees and attempts. Keep local. |
| Prior offline audit worktrees | Its separate main-source at 3133d1d and detached graph-src and pin-src at 6855379 | Audited clean. Keep local, along with the disposable SQLite-absent environment. |
| Unrelated or deferred | PR #129 and the other open PRs, prior presentation snapshots, ignored caches, and scratch diagnostic artifacts | Preserve. The committed classroom packet remains as merged in #226. |

The primary repo originally registered one worktree. It held the two untracked evidence drafts and had no staged changes, unstaged tracked changes, stash or separate backup refs. The nested historical clones were inventoried separately. Their local source refs point to the corresponding snapshots in the table. The prior audit clone also holds its private main comparison ref. The new implementation worktree is independent of those historical directories. Neither the separate #167 checkout nor the open PRs showed a competing reconciliation. The GitHub run list showed no queued or running work for this reconciliation at preflight.

## Runtime inventory comparison

The table uses SHA-256 of committed LF blobs for main and the proof pin, and LF-normalized bytes for the candidate worktree. Both base revisions define the same 17-file proof inventory. The nine other entries, including the artifact-quality validator, memory configuration, fixture and unchanged canonical modules, match all three trees. The review follow-up regenerated the 99-cell notebook twice and changed only zero-based cells 32 and 57 relative to the prior Draft head 1a26626. The regenerated Dell notebook has raw SHA-256 76f5b51aef217029d334e0fef957b74eb23711239dc7cc9bf1004f4c7771bfb9.

| Runtime path | Main SHA-256 | Proof SHA-256 | Candidate SHA-256 | Dell origin | Behavior and disposition |
| --- | --- | --- | --- | --- | --- |
| IntelligentDataDetective_beta_v5_patched.ipynb | 0591ed6b9cb95e94100ef7d7312d1394a52ae5016990e4f300f0065b72887e7d | 3928e03bbe721f6630c347874676b274609a55500038d8297ec481a469f34861 | 703302aa8b975e620d6d7ceb89d6c9c843d0f95e030ae6b48a9d92b1c7fda8fd | efc2177, 71da4c9, 6cb4da2, a12585c | Generated startup and plotting behavior. The review follow-up exposes optional bar metadata and checks revised histogram bins. |
| _patch_notebook.py | 971caa2bd0c3c039e6bbbbf8948b36c0ca06e552179bbaec8ef895cab7c8b18d | 42a65eeaa1be47538134af3dbddf044597383fa8f84fdb3b1f993fda83db408a | 7195b400a7dce053b5ba9df6adc13fd57f775626081c7e0df14b586b7ce8ff56 | efc2177, 71da4c9, 6cb4da2, a12585c | Shell-free metadata and strict chart plans. Keep bins null on retail scatter and box revisions and require a positive integer for revised histograms. |
| idd_manifest.json | f1482aeb1fdbccf1d75a3b03d4d7bd873597aa41376c944dbce332313e1bb00d | 262de1cd36640dc9cfab32c73ae28881d25fbb2b0aea8bc3e586ee059b45bc6e | 0efe5c5623f8973ec434e2ca37c1d7ff02fdc073071e4f4f71ba4526e7bfaedb | a12585c | Refresh the count-bar renderer and façade digests. Verify all seven canonical modules. |
| idd_proof.py | 0d8ffdfe622881017eaffe64b6e5d8277c67f910c3a9f777ed56b800a8474445 | dc2ef6b4849614623fc36e1210c28d628d67e491228d4fbf2acd6c9b014b8dcd | 6c43d82878f5da46146b040f870b94d1a50751bbcd77ca900fdd71a8be63f5ff | 6855379 | Require both frozen validators and their receipt. Prewarm the isolated Matplotlib font cache before the guarded kernel starts. |
| idd_proof_budget.py | 979d1681d7fe0ffd8e89a522d567adb495754c49fc168e1304ce1c77d69fbd40 | b5aa03150071c6e2e7a750aa06807d1fe7b2513a1765edee335178237fa78c29 | b5aa03150071c6e2e7a750aa06807d1fe7b2513a1765edee335178237fa78c29 | a013799 | SDK initialization under the strict kernel boundary. Port startup compatibility with budgets and policy unchanged. |
| validate_run.py | e3bb09ea244e67b3d131c61d0aded09eeb27e2c9467c0f583f24154fe6c13276 | 002ca50fd9de1e3c2eca4a68e6a448733ad50768142ad394ec9ff0da3f197bc6 | d61985b5a28003a798369b215543f54455d5905acc2e2f05f97a3faf27536c4b | 6855379 | Scan the complete logs, preserving markers in nested error records after prose apostrophes. Collapse full UUID and legacy plot suffixes for criterion 9. |
| idd_tools.py | a5398c272f8cb7e2fb2f3154073f96d3a3164aa932e8ec33d4128525dc2c544c | a43d01c5daf280555d699c8665d1c0be152375d3e1f037e762e09ed850ba955a | 9965708d961af0f896d4b03aeb8c83af712fac07965984c4f1be29998d5b704c | a12585c | Canonical categorical count-bar renderer. Validate the category order and return a list of labels. |
| idd_core.py | afb3dbee5e425923d91d448ce62140ddb319dd1b23a1fed980ae174c27e7cbe8 | afb3dbee5e425923d91d448ce62140ddb319dd1b23a1fed980ae174c27e7cbe8 | 1615547edbc01ddef033ed1cbf4ddcda5dd831d662c6af1a2a971076300d7397 | PR #228 review | Re-export the canonical count-bar renderer with object identity. |

Zero-based notebook cells 13, 32, 44 and 57 are the only source changes from main. All seven manifest digests were verified. The original source notebook, model identifiers and settings, request limits and acceptance thresholds were preserved. The follow-up changes only comment handling in PR #227's parser and its regression test. The benchmark, fixtures, acceptance criteria, and security-policy paths stay intact.

## Failure isolation and corrections

- **Synthetic observer.** Current main passed the focused synthetic-success test. The Dell pin reproduced REQUIRED_OBSERVATION_UNAVAILABLE at identity. Its minimal kernel workspace contains idd_proof.py but does not stage validate_run.py. The complete scan runs inside the staged functional validator and returns a checked JSON receipt. This removes the parent-process import and preserves minimal observer staging. The full production staging inventory still requires both validator scripts. Regression cases cover the minimal observer, a missing staged validator, unexpected exceptions, actual validator rejection of incomplete output, and retained recovery/final-hop/path-normalization detections alongside count-bar and opaque-field output.
- **Claim 12 diagnostic.** Selecting claim 12 reproduced five failures and four passes on each baseline. The failed cases were the production deletion cases, active-registry test, and registry-restoration cases for success, missing accessor and exception after write. The AST extractor staged the generated deletion body and canonical registry accessor but omitted the generated _cp5_refuse_dynamic_tool function and its _cp5_budget_policy binding. The probe now stages both actual nodes and reports BLOCKED if they are absent. This repairs the offline loader while the generated production guard remains unchanged.
- **Historical artifact replay.** The candidate validator scripts replayed both saved report directories and exact paired logs on Dell at 12/12 and 9/9 with clear complete log scans. The original files, hashes and mtimes stayed unchanged. These are offline rechecks of saved evidence.

## Verification

Focused verification passed 144 tests with three Windows symlink skips. This run overlaps the complete gates and is not added to their totals. Notebook integrity, full local gate results, exact-head hosted checks and independent review are recorded separately from the historic live evidence.

All listed Dell gates ran without provider credentials on Windows with Python 3.12.10. The initial full smoke run timed out in the visualization fan-in cell at 120 seconds. The same test passed in isolation after the broad suite, with its source and timeout unchanged. Both results are retained. The kernel gate enabled the existing Dell kernelspec. The genuine SQLite-absent rerun used a separate copied environment and was counted as a second dependency mode for one existing test. The broad no-key selection excludes credentialed trajectory tests.

| Gate and command | Exit | Observed result |
| --- | ---: | --- |
| `python validate_notebook_integrity.py IntelligentDataDetective_beta_v5_patched.ipynb` | 0 | 99 compiled cells. |
| `python -m pytest -q -rs test_error_handling_framework.py` | 0 | 16 passed, 1 warning in 1.41s |
| `python -m pytest -q -rs tests/smoke` | 1 | 1 failed, 66 passed in 823.25s (0:13:43) |
| `python -m pytest -q -rs tests/smoke/test_proof_runner_kernel.py::test_cp5_visualization_fanin_and_reporting_in_real_kernel` | 0 | 1 passed in 240.38s (0:04:00) |
| `python -m pytest -q -rs tests/unit tests/integration and root test_*.py except the separate mandatory file` | 0 | 1552 passed, 14 skipped, 59 warnings in 557.60s (0:09:17) |
| `python -m pytest -q -rs tools/diagnostics/test_cp0_diagnostics.py` | 0 | 55 passed in 8.04s |
| `python validate_graph.py --notebook IntelligentDataDetective_beta_v5_patched.ipynb` | 0 | Graph compiled and reported 70 State fields. See the real-kernel topology checks. |
| `IDD_EXPECT_SQLITE_UNINSTALLED=1 python -m pytest -q -rs tests/smoke/test_real_kernel_notebook.py -k sqlite_absent` | 0 | 1 passed, 26 deselected in 42.96s |

The mandatory, broad, smoke and diagnostic suites account for 1,690 distinct passing tests. The focused runs and the second SQLite dependency mode overlap that count. Broad-suite skip categories were 5 Windows symlink, 6 POSIX permission/ownership, 2 optional PyArrow, 1 historical Run 88. The change in totals from the Dell proof baseline includes the #227 benchmark and the new proof and diagnostic regressions.

## Exact-head review and hosted follow-up

The original Draft head a72cc693e8019525d9e81e6c59437c8a4ac9e8b1 passed the exact-branch Windows workflow. Its Linux workflow failed one #227 test, in which an HTML comment's closing line was buffered by the Python 3.12.16 parser. The benchmark incorrectly excluded a subsequent visible claim. Dell reproduced the failure with the upstream CPython 3.12.16 parser and both versions of the parser passed the corrected benchmark and offline replay coverage.

Independent review also reproduced two scanner issues on the original head. A module supplied from outside the frozen workspace could replace the complete-log mask, and text named encrypted_content could conceal markers without reasoning context. The staged functional validator now scans both logs, and the runner validates the receipt and rechecks the frozen source. An absent, invalid, or contradictory scan receipt cannot clear, including a receipt with duplicate JSON keys or non-JSON numeric constants. Masking requires a complete, unnested one-line reasoning record with a response-item ID and an opaque token. A reasoning-shaped value inside an error mapping remains visible to the scanner. Real markers outside its value remain visible, including adjacent log text and ordinary error records.

Follow-up Dell replay used the revised staged validators on both saved successful proofs and the older retail attempt whose opaque value triggered the scanner. Each replay returned 12/12 and 9/9 with a clear complete scan. Original file hashes, mtimes, and the failed historical campaign record were preserved. The exact-head no-key preflights, hosted checks and independent re-review remain separate from these offline replays.

The Linux workflow on cb37de2 passed unit and integration validation, then failed both strict startup scenarios. With a fresh attempt cache, Linux Matplotlib tried to invoke fontconfig's fc-list from inside the notebook boundary. The guard correctly refused that subprocess. Windows had passed the PR integration run. The runner now warms the attempt's Matplotlib font cache using the selected interpreter in a separate credential-free setup process before Jupyter starts. Startup verifies that the cache exists before executing notebook cells. The existing kernel subprocess prohibition and budget controls remain in place.

### Follow-up on the six inline review findings

All 15 focused regression cases failed against 1a26626 before the fixes. The cases cover a top-level provider record and a nested error record after a contraction, duplicate chart slugs, category ordering and façade identity, missing display metadata, retail revision bins, and missing or malformed validator inventories. Independent follow-up review also found quoted-diagnostic cases, including Python string prefixes and a leading apostrophe before a punctuation-led mapping key. The added controls retain complete diagnostics and ambiguous mapping boundaries in the scan view. The scanner retains enclosing mapping context across continuation lines within each timestamped record, and scans the pipeline and console streams separately. It masks only complete one-line reasoning objects.

Offline replay through both revised staged validators returned 12/12 and 9/9 with clear complete-log scans for the historical retail_orders and sample_dirty successes, and for the earlier retail attempt whose opaque token triggered the scanner. The failed attempt remains recorded as failed. These replays use saved outputs and paired logs and do not exercise model or graph execution.

## Formal acceptance boundary

The historical tests show that both datasets completed on the Dell proof revision and independently met the functional and artifact bars. This branch still needs exact-HEAD review, owner approval, and an approved main revision with applicable no-key evidence. Under #165 as written, a fresh separately authorized two-run qualification on the exact accepted main SHA is required. Provider billing from the earlier campaign remains unreconciled. The reported figures are conservative local estimates. No paid execution or provider credential lookup was performed for this reconciliation.
