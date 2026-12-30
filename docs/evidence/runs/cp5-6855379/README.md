# CP5 live proof on 6855379

Prepared for [issue #165](https://github.com/dhar174/intelligent_data_detective/issues/165). The independent review cleared both live runs on the pinned Dell revision. This package records that technical result and the remaining current-main acceptance gates.

## Revision comparison and disposition

| Item | Revision |
| --- | --- |
| Dell live proof and local tag cp5-log-scan-6855379 | 685537951665a0fbc18f4c3c1247d43a603c06f6 |
| GitHub main checked for this package | 3133d1d9ba80593a5ea7c36f2cf75d1012d51696 |
| Common ancestor, PR #226 merge | f73b46ed4a9be1a734226e6236a69da9aa68ab14 |

Both revisions define the same 17-file proof inventory. Ten committed blobs match. The seven differences are in the generated notebook, `_patch_notebook.py`, `idd_manifest.json`, `idd_proof.py`, `idd_proof_budget.py`, `idd_tools.py`, and `validate_run.py`. Generated notebook source differs in zero-based cells 13, 32, 44, and 57. The pinned branch includes changes for strict metadata and client startup, chart planning and plotting, count bars, and recovery-marker scanning. Current main includes PR #227's analytical-fidelity benchmark and the repository security policy.

**The existing runs are valid historical evidence for 6855379 only.** Current main differs in executable behavior and validation. The proof is explicitly bound to its commit and inventoried sources. Integrate the reviewed branch fixes while preserving main's changes, compare the resulting runtime and test inputs, and verify the acceptance candidate offline. Even if the resulting runtime matches, reuse across an exact SHA change would require an explicit disposition on #165. The issue currently requires two exact-current-main runs.

## Preserved live campaign

The owner authorized one retail_orders run and one sample_dirty run after retail passed and cleared independent review. The operator used two fresh isolated notebook workspaces, clean kernels, separate SQLite state, disabled tracing, and no resume. Each run used the committed notebook via run_notebook_live.py --proof with the exact SHA, explicit Dell Python 3.12.10 interpreter and Jupyter kernel, and the same campaign ledger. The second launch included the independently reviewed first attempt UUID. Both final validators ran against each exact output directory and corresponding pipeline log.

| Dataset | Proof attempt | Runtime run ID | Run | Artifacts | Full log scan | Independent verdict |
| --- | --- | --- | ---: | ---: | --- | --- |
| retail_orders | 27a07ba6-c081-4ab0-a753-29965e74ebde | run_default_id-20261228-0404-8b55a7df | 12/12 | 9/9 | Clear | Clear |
| sample_dirty | 1de8f475-4c7a-4ac7-8c47-b59fbb3afab3 | run_default_id-20261228-0409-10706fcf | 12/12 | 9/9 | Clear | Clear |

Both completed 99 cells. Independent review matched all 17 source hashes and all executed cell sources, verified all ten observer stages, and confirmed source and run association and closed kernels. The graph held 70 State fields, 15 nodes, and 33 edges, including 21 conditional edges. Independent raw-log checks found no prohibited markers in either successful run.

- **Retail.** The cleaned 180 rows matched an independent reconstruction from the 184-row input. The reviewer spot-checked revenue and discount analysis. The revenue histogram, discount/revenue scatterplot, and support-ticket/satisfaction box plot were distinct and matched the images in both Markdown and HTML copies and the four-page PDF. The report had seven substantive sections and more than 10,000 visible HTML characters.
- **Sample.** The reviewer reproduced removal of three duplicates and median fills for six value and three score entries from 53 input rows. The cleaned 50 rows matched the run. The 10-bin value histogram, count bar (A = 14, B = 12, C = 24), and score/value scatterplot agreed with the data. The report's means, group summaries, imputation, outlier fences, and Pearson r = 0.0137 matched independent checks. Native workers and evaluator accepted the three figures without revisions. Both Markdown and HTML copies reference the same PNGs, and all three images pixel-match the 105,055-byte, three-page PDF. The report had five substantive sections and more than 6,000 visible HTML characters.

Report sections, figure links, and clean final artifacts support the tested paths relevant to [#115](https://github.com/dhar174/intelligent_data_detective/issues/115) and [#116](https://github.com/dhar174/intelligent_data_detective/issues/116). The archived May 2026 W14 passing baseline and September 29, 2026 5/12 result are historical context. Keep [#118](https://github.com/dhar174/intelligent_data_detective/issues/118), [#119](https://github.com/dhar174/intelligent_data_detective/issues/119), [#140](https://github.com/dhar174/intelligent_data_detective/issues/140), and [#147](https://github.com/dhar174/intelligent_data_detective/issues/147) open for their own current-head checks and owner disposition.

### Prior failures

The previous sample_dirty proof on 6cb4da2 stopped at the visualization workflow because the strict tool surface could not create the planned category count bar. The next retail proof on a12585c passed both validators but failed the full-log scan because it matched W4- inside an opaque provider field. The count-bar contract and the targeted scanner fix bound the later proof to 6855379. The earlier campaign ledger statuses stay failed.

### Spend

The guard settled conservative local upper estimates of $0.382334975 for retail and $0.212686111 for sample, totaling $0.595021086 across 237 admitted requests. There were zero requests or reservations outstanding. This fits the $5 per-attempt and $10 campaign limits. Provider dashboard totals remained unreconciled to campaign traffic. Record the reconciled amount or an explicit owner disposition before formal acceptance.

## No-key verification

The results of the Dell verification are recorded in [the sanitized receipts](receipts.md).

- **Current main.** Both scenarios passed the strict no-key preparation on Dell, using a real kernel with zero production cells executed. The exact main SHA also has a successful [hosted Windows real-kernel job](https://github.com/dhar174/intelligent_data_detective/actions/runs/52659854163/job/162965156978).
- **Pinned proof revision.** Both preserved scenario preflights passed. Dell verified notebook integrity, graph construction, and all 16 mandatory error-handling tests. The real-kernel fallback test passed with the SQLite package physically absent from a separate copy of the Python environment.
- **Synthetic proof kernel regression.** The pinned smoke suite finished with 39 passes and 28 failures. All 27 real-kernel notebook checks and all three scientific kernel checks passed. The failures were in the synthetic proof runner suite. A focused test on the exact pinned revision reproduced `REQUIRED_OBSERVATION_UNAVAILABLE` at kernel identity. Its minimal workspace stages `idd_proof.py` without `validate_run.py`. The scanner fix imports the validator at module load, which causes that workspace to fail before observation. The strict live inventory contains both files. In a disposable checkout, moving the import into `run_validators` passed nine focused tests covering synthetic success, strict sample count-bar startup, and recovery-marker detection. The production checkout and tag remain at the original SHA. The scratch result is diagnostic evidence, and the exact pinned no-key result remains failing.
- **Broad pinned no-key suite.** Unit, mocked integration, and root regression tests completed with 1,520 passes and 14 skips. The skips were five Windows symlink cases, six POSIX permission or ownership cases, two optional PyArrow cases, and one unavailable historical Run 88 fixture. Credentialed trajectory tests were outside the offline suite.
- **Pinned CP0 diagnostics.** The diagnostics finished with 49 passes and five failures, all in claim 12's extracted `delete_rows` harness. The extracted namespace lacks `_cp5_refuse_dynamic_tool`, so the probe fails before it can exercise the intended registry cases. This is a separate failing no-key gate. The diagnostics were preserved as observed on the exact pin.
- **Matrix scope.** The [#164 evidence report](../../issue-164-runtime-matrix.md) records historical Linux and Windows evidence at its own pinned revision. The live Colab clone remains unexecuted. Its runbook and the Colab-style fail-closed control document separate forms of coverage.

The proof evidence and code remain local. This package records no GitHub issue mutation, no formal acceptance, and zero provider requests during preparation.
