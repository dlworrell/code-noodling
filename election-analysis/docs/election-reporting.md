<!--
SPDX-FileCopyrightText: 2026 Donovan Worrell

SPDX-License-Identifier: Apache-2.0
Catalyst-File-ID: urn:uuid:6a2b429b-d08f-4ec3-9018-c75ea86c8559
-->

# Election Result Reporting

## Purpose

This subsystem answers a narrow question reproducibly: given one or more official
election-result snapshots, how exposed is each currently reported decision boundary to
change before certification, and how reliable is the evidence behind that estimate?

It ingests dated VoteWA county CSV exports and Washington `All Results` XLSX
workbooks, preserves source hashes, compares successive snapshots, estimates the
remaining contest-level vote pool, and creates a race-by-race canonical EDOM document.
The Engineering Documents Toolkit (EDT) validates that document and publishes
Markdown and HTML under `election-analysis/reports/<state>/<election day>/`. The same build also writes a compact
plain-text summary that can be pasted directly into Facebook.

Each supported selected boundary can have an **experimental, uncalibrated conditional scenario probability** and a separate **unvalidated** 0–100 evidence rubric. The report begins with a probability-sorted table so close
races and weak evidence can both be found quickly.

The software is experimental and uncalibrated. EDT checks document structure and
provenance; it does not validate a real-world forecast or certify an outcome.

## Lifecycle, stages and legacy migration (EA-01)

[ADR-003](engineering/ADR-003-result-lifecycle-and-stages.md) amends the earlier
forecast contract. Configuration schema 1 remains readable, but now produces
descriptive results with unknown lifecycle/stage and null probabilities. A passed
certification deadline never changes that state automatically. The watcher still
writes schema 1 and therefore cannot implicitly re-enable forecasts.

Schema 2 adds `[election]` fields `report_mode`, `forecast_target` and an
offset-aware `information_time`, plus `[election.status]` and `[[result_status]]`
records. Each contest status binds to a configured `source_id`, exact input
`snapshot_sha256` and `contest_id` (or an explicit `*` for that one source/hash).
Known lifecycle/stage metadata needs an HTTPS authority URL and an offset-aware
`evidence_as_of`. Known stages require `result_version`; RCV rounds require
`round_id`. See the Washington primary configuration for an actual historical
migration: the official recount evidence confirms completion for LD42 while the
underlying summary keeps its original plurality-count stage and bytes.

Current outstanding-ballot scenarios require dated counting evidence for both
the election and contest, a supported plurality stage and an explicit information
time. Only evidence available by that time may be used. Recount, litigation and
full RCV models remain unsupported. Historical, completed, unknown and incompatible
states withhold the calculation, retain descriptive margins and explain why.
Different lifecycles/stages/rounds/result versions are never subtracted as a new
batch. Every original version remains visible in JSON input lineage.

Analysis JSON is schema 4; config schema 3 adds the reviewed `[audit]` contract
in [ADR-004](engineering/ADR-004-scientific-evidence-contract.md). Read per-contest
`evidence`, `scientific_eligibility`, `data_status`, canonical identity, source
publication/count-update/retrieval times and generated time separately. Filename
labels with unknown timezones never establish freshness. The gate supports only
experimental scenarios; `validated_forecast_eligible` remains false until real
held-out evidence and independent review support promotion. Consumers must retain
null probability/pool fields and the named withholding reasons.

The historical Washington primary summary supersedes the earlier prospective
publication. The original can be reviewed at audited revision
`99c03904a7258994bcbc25c2e73ede722d00c461`; its inputs and audit evidence are preserved.
The remaining sections describe the conditional model only when these
prerequisites are met, rather than granting legacy files forecast eligibility.

## Repository layout

Everything for election reporting is in `election-analysis/`, a governed project
scope (Catylist ADR-0004). The workflows in `.github/workflows/` call
`election-analysis/ci/` for their logic.

```text
election-analysis/
├── README.md
├── election_reporting/           Python package (ci/ holds the CI publisher,
│                                 watch/ the source watcher)
├── data/
│   ├── watch.toml                source watcher: state, counties, schedule
│   ├── crosswalks/alaska/        Alaska precinct-to-borough crosswalk
│   └── elections/<state>/<election day>/
│       ├── election.toml         source, forecast, and rule configuration
│       ├── SOURCES.json          provenance of every snapshot
│       ├── input/<source>/       dated plain-text CSV snapshots
│       ├── raw/<source>/         original downloads (XLSX, trimmed JSON)
│       └── areas/<source>/       county and precinct breakdowns (Washington)
├── reports/<state>/<election day>/  generated JSON, EDOM, human summaries, EDT checks
├── ci/                           workflow logic (reports.sh, watch.sh)
├── tests/                        parser, analysis, publication, watcher and
│                                 breakdown tests (offline)
├── tools/alaska_crosswalk.py     regenerates the Alaska crosswalk
└── docs/                         this guide and engineering/ (ADR-001, ADR-002)
```

Commands below run from the repository root with `PYTHONPATH=election-analysis`.

See [`election-analysis/data/README.md`](../data/README.md) for the directory
details and input columns.

## Add an update

During an election's checking window the
[source watcher](#automatic-source-watching) adds updates on its own; merge its pull
request. To add one by hand:

1. Download the official result export.
2. Put it in `election-analysis/data/elections/<state>/<election day>/input/<source>/`.
3. Rename it so the filename contains the report timestamp, for example
   `2026-08-07-1600.csv`.
4. Keep all older files, and record the source in that election's `SOURCES.json`.
5. Run the GitHub Actions workflow named `Election Result Reports`.

Each election directory is built into `election-analysis/reports/<state>/<election day>/`; an
election with no snapshots yet is skipped.

The workflow tests the analyzer, checks out the pinned EDT revision, generates the
report, validates the generated EDOM, and uploads the complete report directory as a
CI artifact. When the regenerated reports differ from the committed ones on
`dev-daily`, it opens (or updates) a pull request into `dev-daily` with them; see
[Automated report publication](#automated-report-publication). Reports reach `main`
only through the Catylist ADR-0013 promotion path (`dev-daily` → `fitment` → `main`)
after that pull request is reviewed and merged.

## Automated report publication

ADR-0006 (AES-DEV-001-R003 and R005) forbids automation from pushing to the default
branch and requires automation-produced commits to be GitHub-verified. The workflow
therefore never runs `git push`. Its behavior depends on the triggering event:

| Event | Behavior |
| --- | --- |
| `pull_request` | Tests, generates, and uploads the `election-result-reports` artifact. Nothing is committed. Stale committed reports produce a warning, not a failure. |
| `push` to `dev-daily`, or `workflow_dispatch` on `dev-daily` with `commit_reports` | If the reports changed, a second job commits them to the workflow-owned branch `automation/election-reports` and opens or updates a pull request into `dev-daily`. |
| `push` to any other branch, or dispatch from another branch | Tests, generates, and uploads the artifact only. |
| `schedule` | No scheduled trigger for this workflow. The separate Election Source Watch is scheduled; merging its snapshot pull request into `dev-daily` can trigger report generation via the push above. |
| Reports unchanged | Nothing is published. |

The publisher (`election_reporting/ci/publish_reports.py`) enforces the route before
any write. It refuses every base except `dev-daily`, and refuses a generating commit
that is not on `dev-daily`. An open automation pull request left from the earlier
default-branch route is retargeted to `dev-daily` rather than duplicated. Several
open pull requests from the same automation branch are refused.

The publishing job runs `python -m election_reporting.ci.publish_reports`. It
builds the commits on `automation/election-reports-staging` from the analyzed
commit using GitHub's GraphQL `createCommitOnBranch` mutation. GitHub signs the
commits, so they show **Verified**. A timed-out create request (HTTP 504) may
already have landed. If the staging tip moved, the publisher continues only if
the tip remains stable and GitHub verifies the exact commit identity, its sole
expected parent, and the full repository tree for that batch. If the tip is
still the expected parent, the write did not land: the publisher retries it up
to three times (after 15, 30 and 60 seconds) with the same `expectedHeadOid`.
A late-landing original therefore makes the retry fail instead of creating a
second commit, and the landed commit is verified as above. A missing or
mismatched tip, any other error, or a fourth timeout stops the job before
publication. After
the complete tree is verified, the publisher promotes the last commit to the
workflow-owned `automation/election-reports` branch, with a lease if the branch
already exists. If the branch already carries the exact verified reports on the
same analyzed base, the publisher ensures the pull request without a new commit.

The commit and pull request title omit `[skip ci]` so the pull request's checks are
not suppressed. Note that GitHub does not start new workflow runs for events created
with `GITHUB_TOKEN`, so checks on the automation pull request do not start on their
own: a maintainer can start them by closing and reopening the pull request (or by
pushing a commit to it). Merging it does not retrigger report generation, because
`election-analysis/reports/**` is not in the workflow's `push` path filter.

Permissions are least privilege: the workflow default is `contents: read`; only the
publishing job receives `contents: write` and `pull-requests: write`. The workflow
never uses `pull_request_target`.

> **Maintainer setting required.** The pull-request step only works when a repository
> administrator enables **Settings → Actions → General → Workflow permissions →
> "Allow GitHub Actions to create and approve pull requests"**. Without it, the
> verified commit still lands on `automation/election-reports`, but the job fails
> with a message naming this setting; open the pull request from that branch by hand
> or enable the setting and re-run the workflow.

## Run locally

Python 3.11 or newer and EDT are required. From the repository root, with EDT
checked out next to it:

```bash
PYTHONPATH="election-analysis:../engineering-docs-toolkit" \
  python -m unittest discover -s election-analysis/tests -v

PYTHONPATH="election-analysis:../engineering-docs-toolkit" \
  python -m election_reporting \
    --config election-analysis/data/elections/washington/2026-08-04/election.toml \
    --output election-analysis/reports/washington/2026-08-04
```

The CI pins EDT commit `bca66c1e2d2a9bf9c05f9429e618299216a17f27` so identical
inputs use the same publication engine.

## Automatic source watching

`election-analysis/data/watch.toml` selects states and counties by name, one `[[watch]]`
table per state:

```toml
schema_version = 1

[paths]
elections = "elections"   # election-analysis/data/elections/<state>/<election day>/

[[watch]]
state = "Washington"
counties = "all"            # or names, e.g. ["King", "Snohomish", "Pierce"]
election = "2026-11-03"

[watch.schedule]
polls_close = "20:00"
not_before = 2026-11-03T21:00:00-08:00
```

`python -m election_reporting.watch` (see
[ADR-002](engineering/ADR-002-election-source-watcher.md)) works out the rest:

| Step | What it does |
| --- | --- |
| Places | Resolves county names against the Washington results site (`results.votewa.gov`), which serves the state and all 39 counties; an unknown name fails with the list of valid ones. |
| Election | This deployment pins `2026-11-03`. The generic `next` selector remains available for other configurations, but cannot be combined with a hard `not_before` gate. |
| Window | The configured `not_before` floor holds Washington until 21:00 PST November 3, 2026, before any metadata or result request, including forced runs. The window then runs until the end of the last certification day: state 30 days after a general election and 17 after a primary; counties 21 and 14 (RCW 29A.60.190 and 29A.60.250). Every 30 minutes until 02:00 after election night, then hourly. Each state's `[watch.schedule]` table can override any of these. |
| Sources | State: the Secretary of State's `All Results Excel` report, which includes ballots cast, overvotes, and undervotes, and the `Summary and Precinct Results Excel` report for county and precinct breakdowns (see [County and precinct results](#county-and-precinct-results)). King County: the county's own nightly `webresults-YYYYMMDD.csv` export, stored byte for byte. Other counties: the results site's data API. |
| Output | A plain-text CSV per place and snapshot in `input/`, the original in `raw/` (workbooks as-is, API JSON trimmed to results and gzipped), and a `SOURCES.json` record with the source URL, retrieval time, source timestamp, and SHA-256 of each file. A snapshot is saved only when its content changed, and never before any votes are reported. |
| States | Each state is planned and fetched on its own schedule and in its own directory; one state failing does not stop the others. |
| Config | Creates `election.toml` for a new election (state priority 100, counties 10, certification dates filled in) and appends sources when places are added later. |

When VoteWA returns different retained JSON for the same normalized CSV hash
and place, the watcher saves the new raw capture and links its ledger record
to the earliest existing physical CSV for that hash. It does not write a
duplicate input or remove historical files. The original physical snapshot
remains the count/publication reference; later retrieval observations do not
move the count clock. Carry-forward verifies the hashes and refuses to overwrite
a conflicting copy of that shared input.

The **Election Source Watch** workflow launches hourly at :07 UTC for offline
validation. An external backup scheduler, outside this repository, dispatches
it with `force=false`; under the owner's decision (2026-11-03: two hourly
schedules on opposite sides of the hour) its intended minute is :37. The
backup's actual configuration is not recorded or guaranteed here. Per-state eligibility is unchanged: a state on its 30-minute cadence is
collected in a half-hour slot only when a run lands in that slot, so losing
either trigger halves its cadence. Neither trigger can make a state fetch early
or bypass its floor, and `force=true` is never used by the backup. Its `watch.sh` entry points gate pending-branch lookup,
carry-forward, live collection and publication before those operations run.
They all exit successfully without those operations while every state is held.
The first gate opens at 02:00 UTC November 4 (21:00 EST November 3); per-state
runtime gates still hold the later states. Fixed end dates keep later annual
cron occurrences from contacting the result sources. It exits early when a run is not due, and publishes new snapshots as a GitHub-verified commit on the
workflow-owned `automation/election-sources` branch with a pull request into
`dev-daily`, using the same publisher as the reports. Schedules run on the default
branch, so the job checks out `dev-daily` and proposes snapshots against that commit. Snapshots waiting in an
unmerged pull request are carried forward into each run (only files recorded in
that branch's `SOURCES.json`, each checked against its SHA-256), because the state
overwrites its report files and an earlier version cannot be downloaded again.
Merging the pull request triggers report generation. Run it by hand with
**Run workflow → force** to override cadence/end after the hard start boundary.
See the [2026 gate table](../README.md#november-3-2026-collection-gates). No
metadata requests or snapshots are produced for a state before its floor.

The results API reports valid votes but not ballots cast, overvotes, or undervotes
for county data, so for those counties the contest denominator is the vote total.
Every contest from the API also carries the counties it spans; a county source's
share of a multi-county contest is reported as not controlling, and the statewide
totals control when the state reports the contest.

### Downloaded originals: kept and archived to Dropbox

Owner rule, 2026-11-03: every file the watcher downloads is saved unmodified,
retained for 30 days and archived in Dropbox, one directory per state, each
file with a header and a SHA stamp. The Dropbox app has access to its own
folder only (App folder access), so the archive lives in
`/Apps/election-analyser/data/`.

Current owner decision (2026-11-03): the Dropbox step is deferred. No
Dropbox secrets are configured, so each run's archive step reports "NOT
archived", and the run's 90-day GitHub artifact is the retained copy. The
owner downloads the artifacts and moves them manually each day. The
Dropbox upload below applies only once the secrets are added.

What happens, and when, with Dropbox configured: each run uploads the files it downloaded to Dropbox
in the same run, right after snapshot publication, so Dropbox holds the
archive from the start. The run's GitHub artifact is a 90-day fallback copy.
`archive_after`, 30 days after a file's first retrieval, records the end of
the 30-day retention window; it is informational, and no job reads it.

How a run does it:

1. `ci/watch.sh fetch` runs the watcher with `--keep-originals
   "$ORIGINALS_DIR"` (outside the checkout). Every successful response body
   (discovery pages, workbooks, CSV exports, API JSON) is written as
   `<state>/<sha256>.<ext>`, exactly as served, with its header beside it as
   `<state>/<sha256>.header.json`: SHA-256, byte length, first retrieval (URL,
   time, `Last-Modified`, `ETag`, `Content-Type`) and `archive_after`, 30 days
   after first retrieval. `MANIFEST.json` lists every retrieval in the run.
   If a file cannot be saved (for example a full disk), the run warns and
   the snapshot fetch carries on.
   A manifest write failure logs `could not write the originals manifest` and
   does not itself fail the fetch.
2. The workflow uploads the directory as the run's
   `election-originals-<run>-<attempt>` artifact, kept for 90 days.
3. After snapshot publication, `ci/watch.sh archive` copies the same layout
   to Dropbox: `/Apps/election-analyser/data/<state>/<sha256>.<ext>`, the
   header beside it, and the run manifest as `manifests/<run>-<attempt>.json`.
   Uploads never overwrite. When a file is already present, its Dropbox
   content hash is compared with the local bytes: a match is "already
   archived (verified)"; different bytes, a folder in the way, or a failed
   check is an error. Every header is uploaded too. When its body was
   already archived by an earlier run, a header already there as a file is
   the first archived one and is kept (later retrievals are recorded in each
   run's manifest); a missing header is uploaded, so a retry repairs an
   interrupted run. A run counts as archived only if every body, header and
   the manifest succeeded. A network error or timeout fails that one file; the others are
   still attempted. A failed upload marks the
   step red without affecting snapshot publication.
   If there is no `MANIFEST.json` when the archive runs, it logs
   `No downloaded originals to archive.` and uploads nothing, even if bodies
   and headers were saved. A failed manifest update can also leave an existing
   manifest that omits later retrievals. Check the run's GitHub artifact for
   saved files and retain it; rerun if a fresh capture and manifest are needed.

Dropbox credentials are the repository secrets `DROPBOX_APP_KEY`,
`DROPBOX_APP_SECRET` and `DROPBOX_REFRESH_TOKEN`, for a Dropbox app named
`election-analyser` with **App folder** access and the
`files.content.write` and `files.metadata.read` scopes (the second is for
the content-hash check). It cannot see anything outside its own folder.

Status words are kept distinct: a file is *captured* when the keeper saves
it on the runner, *backed up* when it is in the run's 90-day artifact, and
*archived* only when it is in Dropbox, uploaded or verified by content hash.
Without the secrets the archive step says the run was NOT archived and exits
successfully so snapshot publication is never blocked. Such runs are not
replayed to Dropbox automatically once the secrets exist; copying earlier
artifacts to Dropbox is a separate backfill.

This covers the files the repository keeps only in derived or trimmed form:
the Washington "Summary and Precinct Results" workbook and the VoteWA JSON.
The originals are not committed through the snapshot pull request, because a
21 MB workbook in a GraphQL `createCommitOnBranch` request could make
snapshot publication itself fail. Match a snapshot to its original by
`source_url` and `retrieved_at` in `SOURCES.json`. A failed request has no
body to keep; it is reported in the run's errors and coverage as before.

### Alaska

```toml
[[watch]]
state = "Alaska"
counties = "all"    # or names such as ["Anchorage", "Bethel", "Kenai Peninsula"]
election = "next"
```

| Step | What it does |
| --- | --- |
| Places | Alaska has no counties. Its county equivalents are 19 boroughs and 11 census areas; names resolve against [`crosswalks/alaska/precinct-borough.csv`](../data/crosswalks/alaska/README.md), with or without "Borough" or "Census Area". |
| Election | The primary is the third Tuesday in August (AS 15.25.020) and the general the Tuesday after the first Monday in November of even years (AS 15.15.020); election IDs follow the Division of Elections (`26genr`). |
| Window | This statewide deployment starts at 21:00 HST November 3, 2026 (22:00 Anchorage / 07:00 UTC November 4), one hour after the last Aleutian poll closing, until the State Review Board's target certification day: 22 days after a general election and 13 after a primary, from the Division's 2026 calendar. |
| Source | The precinct results CSV linked from `www.elections.alaska.gov/election-results/e/?id=<election>`, kept gzipped in `raw/alaska/`. A file last modified before polls closed is skipped, because the Division reuses one path a year and the link can still serve the previous election's file. |
| Output | `input/alaska/` holds statewide totals from every row. Each borough or census area gets `input/<borough>/` from its election-day precincts only: absentee, early, questioned and remote ballots are reported per House district, and federal-only overseas ballots statewide, so they appear only in the statewide totals. |
| Rules | `election.toml` sets `default_rule = "top_four"` for a primary and `"rcv"` for a general election; ballot measures and judicial retention questions stay `winner`. |
| TLS | `www.elections.alaska.gov` serves the wrong intermediate certificate. The watcher adds the published GlobalSign GCC R46 OV TLS CA 2025 intermediate for that host only (`watch/certs.py`, SHA-256 checked); verification is never turned off. |

Statewide totals from the watcher match the Division's own *Election Summary
Report* for the 2026 primary. The frozen 2024 derivative first-choice archive
records Ballot Measure 2 failing by 737 votes and U.S. House first choices with
no majority. These are stage-specific descriptive records. The separate reviewed
[result-version ledger](../tests/fixtures/official-result-versions.json) records
the later official Measure 2 recount margin of 743 votes and the U.S. House
final RCV allocation; its source/acquisition and incomplete-accounting limits
remain explicit. The archived 737 margin is not the final recount outcome.

### Maine

```toml
[[watch]]
state = "Maine"
counties = "all"    # or names such as ["York", "Cumberland"]
election = "next"

[watch.schedule]
election_night_every_minutes = 1440
every_minutes = 1440
```

| Step | What it does |
| --- | --- |
| Election | June primaries (second Tuesday, even years) and November elections every year: general elections in even years, referendum elections in odd years. |
| Window | Maine posts no election-night state results. Official results arrive as office workbooks over the following weeks (the 2026 primary's final files are dated 21 days after it, the 2024 general's corrected files 30 days after), so the watcher checks once a day for 35 days from 20:00 Eastern on election day. No certification date is published, so `election.toml` gets none. |
| Source | Every `.xlsx` linked under the election's headings on `www.maine.gov/sos/elections-voting/election-results-data` (or the year's page for an earlier election). Cast vote record exports, candidate lists and the President-by-congressional-district view are skipped. Each snapshot keeps the workbooks in one reproducible ZIP with a `SOURCES.txt` of URLs, `Last-Modified` dates and SHA-256 checksums. |
| Parsing | Workbook layouts vary by office and year: names above or below the column-header row, misspelled headers, `BLANK` and `TBC` columns, county subtotal rows, unlabeled total rows, referendum questions grouped across columns, precinct-level ranked-choice first choices. Every block is reconciled to the workbook's own total row; a block that does not reconcile, or has no total row, is left out and reported as an error, never guessed. |
| Output | `input/maine/` holds statewide totals; each county gets `input/<county>-county/` from its municipal rows. `STATE UOCAVA` (military and overseas) rows have no municipality, so they are in statewide totals only. |
| Rules | Governing RCV scope follows the office and election type, independently of the webpage's ranked/non-ranked grouping. Raw first rankings remain diagnostics; supplied official finalists and ballot eligibility are separate evidence. Inferred/default rules cannot authorize numeric scenarios. |
| HTTP | `www.maine.gov`'s firewall refuses every non-browser client, including honestly identified ones, so that host alone receives a browser User-Agent; every Maine snapshot's `SOURCES.json` note says so. The issue was reported to the Secretary of State's elections division on 2026-10-23. |

Every workbook of the 2024 general election (14 files, 262 contests) and the
2026 primary (29 files, 418 contests) parses and reconciles to its totals.

For the 2026 general election, the archived November 24 Maine workbook bundle
(SHA-256 `8d0dc52d584a5677acfaf359d7709dc9845e39070f5af7098f6838f7f4fdb5e8`)
is regression evidence. In the U.S. Senate workbook (SHA-256
`d2bdced144e80007dd32ed19ac206469d367b2fbec19cb56cedba3467fe80101`), the
Woodstock/Milton Twp municipality row has a blank county cell. For U.S. Senate
workbooks, the parser attributes a row like this only when adjacent explicitly coded rows and the
following labeled county subtotal reconcile in every numeric column.
The workbook's overall total still has to reconcile separately. The office label
`U.S. Senate` uses the same federal RCV rule as `United States Senator`. In county
referendum workbooks, an explicit YES or NO takes precedence over a question
title stacked in the same choice column.

After the parser fix lands on `dev-daily`, rerun **Election Source Watch** and
review its source snapshot PR before merging. When the upstream bytes are
unchanged but the normalized output changes, the watcher appends a uniquely
named CSV and keeps earlier snapshots and raw evidence. It retains the
original source publication timestamp: this is a normalization correction,
not a new vote count. Confirm the new snapshots against the workbook totals
before merging the regenerated **Election Result Reports** PR. This correction
does not waive coverage or ballot-count reconciliation for other findings.

Two source advisories for this election mark contests incomplete without
changing any count. Each is pinned to the SHA-256 of one archived workbook, so
a corrected workbook with different bytes no longer carries it:

- **York County Referendum (issue #302).** For contest
  `york-county-referendum-york` from the `maine` and `york-county` sources,
  when the workbook SHA-256 is
  `387af30dafc13f6d45fd5b300421a199004f35ab9dd3b2a814fe365dd7daea20`,
  `evidence.source_facts` sets `coverage_complete` to `false` and puts the
  unresolved Saco ballot discrepancy first in `coverage_findings`. The
  published counts stay as they are (126,824 ballots statewide, including
  UOCAVA; 126,156 in the county's municipal rows).
- **Androscoggin County Sheriff (issue #300).** When the Maine coverage record
  in the election's `SOURCES.json` lists the Sheriff workbook
  `654bc869fe0aa465c088528200803e557ab4dfb9cb646cbabf34382cacbd4894` with its
  unreconciled block (30,928 votes against a printed total of 39,406), the
  parser has left that block out, so the contest has no row in the analysis.
  `analysis.json` lists it instead under `coverage_summary.withheld_contests`,
  one object per contest with `contest_id`, `source_ids`, `workbook_sha256`,
  `source_url`, `status` (`withheld_unreconciled_source`) and `finding`; the
  key is absent when nothing is withheld. The Markdown and HTML reports print
  each `finding` after "Coverage findings:" in their source-coverage
  paragraph. The block's diagnostic is no longer attached to the other
  counties' Sheriff rows, whose coverage stays incomplete/unverified.

Election-level lifecycle evidence also follows a replay clock. When
`[election] information_time` is set and `[election.status] evidence_as_of`
is later, the report shows the default unknown status (lifecycle and
tabulation stage `unknown`, no authority URL or evidence time), because that
evidence had not been observed at the replay time; vote counts are the same
either way. Without an information time the known status is shown (see the
election's `STATUS.md`). Tests: `tests/test_election_reporting.py`
(`YorkSourceAdvisoryTests`), `tests/test_election_reporting_publication.py`
(`MaineSheriffCoverageTests`) and `tests/test_maine_2026_lifecycle.py`.

Locally:

```bash
export PYTHONPATH=election-analysis                           # from the repository root
python -m election_reporting.watch plan              # resolve, show, and write election.toml
python -m election_reporting.watch status            # offline eligibility, no HTTP
python -m election_reporting.watch fetch --force     # ignores cadence/end, never not_before
```

### Capture-only states

Owner decision (2026-11-03): beyond the three parsed states, the watcher keeps
unmodified copies of the official result files of eight more states, selected
in `data/capture.toml` and fetched by `election_reporting/watch/capture.py`.
Nothing is parsed or committed; the files go into the run's 90-day
`election-originals-*` artifact with the parsed states' originals.

| Platform | States | Files kept each run |
| --- | --- | --- |
| Enhanced Voting (the results.votewa.gov API) | Georgia, Virginia, Rhode Island, Utah, Idaho | jurisdiction list, each same-day election's metadata, every published report file, statewide results JSON, each county's or town's results JSON (local contests) |
| Clarity | Colorado, Iowa | election list, version, settings, statewide `detailxml.zip` and `summary.zip`, each county's `detailxml.zip` (precincts and local contests) |
| NC State Board of Elections | North Carolina | the statewide precinct zip (every county and contest) |

Each state's `not_before` is a hard floor at the close of its last polls; no
request is made before it, and there is no force option. Collection runs on
every run for eight hours, then in the first hour of each three-hour slot
until December 4. The slot is an hour wide so the hourly :07 run alone lands
in every slot, whatever the minute of the state's floor; the external :12 and
:42 backups only add runs.
`ci/watch.sh fetch` runs the capture before the watcher's own gate, within a
240-second budget, and a capture failure is only a warning. Statewide files
come first; county files follow while the budget lasts, in an order that
rotates each half hour. Limits: the due check uses clock slots, so two runs
in one slot can both fetch; a file is stored once per run by SHA-256, but the
requests are still made. Arizona (moving to Enhanced Voting tonight) is not
included: its results host refuses non-browser clients.

## Supported source formats

King County CSV-shaped exports require `ContestOrder`, `Contest`, `Contest ID`,
`Choice Order`, `Choice`, `BallotsWith Contest`, and `Votes`.

The watcher's normalized CSV adds optional `Contest Overvotes`, `Contest
Undervotes`, and `Counties` columns, which the analyzer reads (see
[`election-analysis/data/README.md`](../data/README.md#input-columns)).

The official Washington `All Results` XLSX workbook is read directly without
third-party spreadsheet dependencies. Only `Summary Results` is ingested. Rows with a
`Choice ID` define choices; `Over Votes` and `Under Votes` remain outside candidate
totals. The contest denominator is the larger of the workbook's `Ballots Cast` value
and the auditable sum of valid votes, overvotes, and undervotes. This reconciles an
export where a county has vote tallies but temporarily reports zero ballots, while
preserving the larger reported count when detailed tallies are incomplete. Adjusted
denominators are disclosed in JSON and beside the affected race in human reports. The
reader limits the workbook's total uncompressed size to 50 MiB before parsing.

Normalized names are search labels, not authority to merge source records.
Only an explicit election/jurisdiction/office/source-ID/name crosswalk establishes
a canonical contest and a complete controlling representation. County slices and
unreviewed records remain separate. Area joins require reviewed office/ID/county
aliases; generic names and reused local IDs never authorize a join.

## Decision rules

The analyzer deliberately separates the decision boundary from the displayed rank:

- Washington candidate primaries with three or more named candidates use the
  second-versus-third top-two cutoff.
- Washington general elections set `[analysis] default_rule = "winner"` (the
  watcher writes it into a new general election's `election.toml`), so every
  candidate contest uses the first-versus-second boundary.
- Candidate contests with no more than two named candidates have no modeled top-two
  qualification boundary because both named candidates advance under the default rule.
- Binary ballot measures and precinct committee officer races use the first-versus-
  second winner boundary.
- Washington judicial and Superintendent of Public Instruction contests evaluate both
  the top-two cutoff, when applicable, and whether the leader remains above 50 percent.
  VoteWA's abbreviated `Justice Position` labels are recognized as statewide judicial
  contests and therefore also receive a county-slice warning when only King County is
  available.
- Generic `Write-in` totals are excluded from named-candidate ranking but remain in the
  judicial majority denominator.
- `[analysis] default_rule` replaces the Washington inference for every candidate
  contest that no `[[contest_rules]]` entry names; binary measures stay `winner`.
  Alaska elections use it:
  - `top_four` (Alaska primaries) models the fourth-versus-fifth cutoff, because the
    top four candidates advance to the general election.
  - `rcv` (Alaska general elections) reports a raw-first-ranking diagnostic
    without a winner or stopping-rule claim. Maine governing scope follows office
    and election type, regardless of the webpage section. Anonymous patterns can
    reproduce final allocation to **supplied official finalists**, conserving all
    six Maine CD2 exports; this is not an independent eligibility/elimination engine.

Inferred/default rules are descriptive. A numeric scenario requires a reviewed
`audit.rules` record with election/office scope, authority and supported passage
requirements. Unsupported supermajority/quorum rules withhold calculations.
The rule's `election_type` must equal `audit.election_type`, and its `office`
must equal the unique office in the reviewed canonical identity. Missing or
mismatched scope withholds the scenario. A selected pair can reverse without
capturing every possible change among other candidates; all public tables and
short summaries name that exact event.

Use `[[contest_rules]]` in `election.toml` to override a contest with `winner`,
`top_two`, `top_four`, `rcv`, `wa_judicial`, `automatic`, or `ignore` when the
inference is not correct.

## Remaining-vote calculation

`expected_final_ballots` is retained for legacy description and never enables a
forecast. The reviewed `audit.remaining_pools` entry requires a timezone-aware
`as_of`, compatible information/source times, exact jurisdiction/category coverage,
and either an official authority/count (including an explicit zero) or ordered
`low/base/high` sensitivity scenarios with a documented `basis` and
`category_basis` (covered ballot categories and acceptance assumptions). Nonzero counts also
require explicit contest and selected-pair participation fractions. No final-total
backfill is permitted. Turnout overrun and missing counts do not prove zero.

The mapped number of future decision votes is `round(ballots * contest_fraction *
pair_fraction)` for a selected pair. Each low/base/high scenario is propagated
through the probability calculation and labeled sensitivity, never a confidence
interval. The exact strict-reversal threshold is `floor((M+R)/2)+1`; loss of a
strict majority uses `ceil((M+R)/2)`. Ties remain unresolved.

Short summaries and risk tables retain source-age/coverage context, the exact
selected event, dated pool, geographic/category coverage and participation
assumptions beside numeric scenarios. See [ADR-005](engineering/ADR-005-audit-acceptance-and-archive-evidence.md)
for version-2 official result selections, partial recount accounting, bounded
archival readers and the remaining historical-validation evidence gap.

## County and precinct results

Washington elections declare county and precinct breakdowns with `[[areas]]`
tables in `election.toml`; the files and their columns are described in
[`election-analysis/data/README.md`](../data/README.md#county-and-precinct-breakdowns).
The report's **Geography: county and precinct results** section and
`county-breakdown.csv` (contest, county, ballots, votes per choice and county
leader for every controlling race) come from the latest county snapshot.

| Part | What it shows |
| --- | --- |
| Reconciliation | County sums against the statewide totals and precinct sums against county totals, per contest and choice (labels compared without case). Differences are listed as data-quality findings and never adjusted. A county with county votes but no precinct rows is reported as missing precinct detail, not as a mismatch. |
| County changes | Between the last two county snapshots: the counties that added the most ballots, and for the ten closest races the counties whose margin moved most. |
| Precinct changes | The same between the last two precinct snapshots. |
| Remaining ballots | Legacy date-only county counts remain descriptive and withhold numeric county scenarios until a reviewed publication/category/participation contract is supplied. |

On the 2026 primary (certified data, Sep 11 2026), 974 county-versus-statewide and
5,874 precinct-versus-county comparisons reconcile with no mismatches; the state's
precinct sheet has no King County rows (151 contest-county pairs).

## Statistical change probability and evidence rubric

`disjoint_tempered_beta_binomial_v2` uses preceding history capped at 300 effective
observations and a separately weighted latest verified new-ballot batch capped at
200. The latest batch is subtracted from the historical pool before weighting.
Only explicitly classified nonnegative compatible new-ballot increments contribute
as a new batch; corrections, transfers, recounts, unknown changes and duplicate
bytes do not. These caps are hand-set and unvalidated.

Finite beta-binomial tails use a full-support normalized log recurrence through
200,000 future decision votes. Larger calculations are withheld. The numerical
policy is 1e-8 absolute / 1e-6 relative tolerance (relative floor 1e-10), checked
against rational small-case and independent SciPy references including 5,000,
5,001, skewed and 200,000-vote cases. Numerical accuracy is not calibration.

Every probability names a selected pair or selected-leader majority event. It is
not a full top-two set probability, an RCV outcome probability, or a joint chance
that any boundary changes. Maximum boundary bands are triage only.

The evidence rubric is an unvalidated heuristic, capped at 50, starting at half
the configured source rubric with penalties for small/reconciled/partial pools.
Repeated cumulative snapshots receive no independent-validation bonus. Explicit
fields expose stage, source age, coverage, provenance, remaining-pool basis, rule
support and calibration. Rubric grades are not correctness probabilities.

The prospective validation scaffold enforces frozen protocol/model lineage,
pre-outcome input times, held-out election/contest groups, no tuning leakage and
preregistered baselines. It reports group-weighted Brier/log loss, calibration bins
and group bootstrap uncertainty when eligible inputs exist. No eligible real
held-out series has been acquired; the 539-record 2024 replay is descriptive
source ingestion and cannot establish forecast accuracy.

## Risk bands

The exposure label is derived directly from the modeled probability:

| Label | Modeled change probability |
| --- | ---: |
| Toss-up | 40% or higher |
| High | 25–40% |
| Meaningful | 10–25% |
| Low | 2–10% |
| Very low | under 2% |

The exact probability, threshold share, remaining-vote estimate, effective model name,
and reliability rationale are retained in `analysis.json`.

## Facebook summary

`facebook-summary.txt` is a copy-ready plain-text post rather than a Markdown table. It
includes the six highest-probability controlling decisions outside precinct committee
officer races, up to three PCO decisions at or above 10 percent, the overall exposure
counts, and the reliability-grade distribution. Each listed decision retains its
margin, probability, and reliability score.

When a statewide export requires ballot-denominator reconciliation, the post also
reports how many controlling contests were adjusted and explains that the adjustment
reduces the reliability score.

The post links to the complete report and repeats the model caveat so the summary does
not circulate without its central limitation: the values are conditional estimates,
not official results or race calls.

## Scope and authority

Each input source has a priority. When matching contests exist in more than one source,
the higher-priority current snapshot controls. The included configuration gives the
Washington aggregate priority over King County.

When only King County data exists for a congressional, legislative, appellate, or
statewide race, the analyzer marks it `controlling: false`. Its local movement remains
visible, but the report explicitly refuses to present that slice as the official
outcome forecast.

## Generated evidence

`election-analysis/reports/<state>/<election day>/analysis.json` is the version-2 machine-readable analysis and
includes every input SHA-256 digest, probability, model identifier, reliability score,
and reliability rationale. `canonical-document.edom.json` is the semantic publication
source. EDT writes the human report plus validation, reference-graph, and quality
evidence:

```text
election-analysis/reports/<state>/<election day>/
├── analysis.json
├── canonical-document.edom.json
├── election-analysis.md
├── election-analysis.html
├── facebook-summary.txt
├── county-breakdown.csv          when a race has reviewed county names
└── edt/document/
    ├── validation.json
    ├── validation.md
    ├── reference-graph.json
    ├── reference-graph.md
    ├── quality.json
    └── quality.md
```

### Audit of the generated reports

`ci/reports.sh generate` ends by running `ci/audit_reports.py`, which shares no code
with the generator. It lists the contests in the saved files itself and fails the build
when a file was not read, or a contest is missing or comes from an older file. It also
fails when a vote differs from the saved input (or from the original download, where
that is JSON, Alaska's CSV or Washington's workbook), when the HTML or Markdown leaves
out a race or prints its votes under another race or source, when a table has no name
for a screen reader, or when the HTML's number of headings or tables differs from
`canonical-document.edom.json`. The report and its folder must also agree about
`county-breakdown.csv`: the audit fails when the report names it and it is not there,
and when it is there and the report does not mention it. EDT's own quality score
checks the document's structure only; it cannot see any of these.

It warns, without failing, when an election is still marked as counting after its
certification date or after every saved county file says the results are official. A
person then checks the authority and updates `[election.status]`.

### Notices

`[election] notices` is a list of sentences shown at the top of the report and the
social summary. Use it for something a reader must know that the counts cannot show,
such as a recount after collection stopped. It needs `[election.status]`, and a replay
from before that evidence hides both.

When a certified election has notices, the opening sentence says the election is
certified and points to them instead of saying "Certified results". It does not say
what the notices are about, so a notice about older counts must say so itself.

## Known limits

- The expected final ballot count is a planning forecast and must be updated if the
  election authority changes its forecast.
- Statistical probabilities are conditional on a fixed remaining-ballot estimate and
  a tempered exchangeability model; the reliability score exposes, but cannot remove,
  that model risk.
- The tool does not infer unreported ballots by geography; county remaining-ballot
  counts must be declared in `[[remaining_ballots]]`.
- It does not automatically determine recount eligibility, adjudicate write-in
  candidates, or replace jurisdiction-specific election law review.
- A missing controlling aggregate produces a scope warning rather than a false
  statewide conclusion.
- Certification dates are documentation metadata for the report; the watcher derives
  its checking window from the statutory deadlines, not from a published schedule.
- Contests that span counties are summed only through the statewide source; two
  watched counties' shares of a multi-county local contest are not combined.
