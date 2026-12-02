<!--
SPDX-FileCopyrightText: 2026 Donovan Worrell

SPDX-License-Identifier: Apache-2.0
Catalyst-File-ID: urn:uuid:c76844af-4c96-4ad1-b28d-52d34e954479
-->

# Maine November 3, 2026 general election status

The [Maine Secretary of State's November 23 announcement](https://www3.maine.gov/sos/news/official-results-november-2026-general-election)
records submission of the official tabulation to the Governor that day and
reports 731,486 ballots cast statewide. It does not give a submission hour.
[Title 21-A, §722](https://legislature.maine.gov/statutes/21-a/title21-Asec722.html)
treats submission of the certified tabulation as final except for contests
with recounts pending.

The report's **Final tabulation** label refers only to this state-level
submission. It does not certify individual imported contest or county
snapshots, establish their geographic completeness, or identify any RCV final
round. Existing coverage and reconciliation caveats and the presumption
against publishing forecasts are unchanged. The source result counts are
unchanged.

Under [ADR-003](../../../../docs/engineering/ADR-003-result-lifecycle-and-stages.md),
`evidence_as_of` records when the announcement was verified for this analysis
(December 2, 2026 at 05:50:38 UTC), not when submission or publication happened.
The ordinary descriptive report has no explicit historical information time
and can show the known status. A replay whose explicit information time is
earlier than the evidence observation does not show it.

The [November 16 District 18 recount announcement](https://www1.maine.gov/sos/news/maine-secretary-states-office-affirms-bosworth-winner-senate-district-18-following-recount)
gives 10,413 and 10,360 candidate votes and 504 blanks. These match the numerical
tallies in the archived statewide District 18 rows. The announcement uses
different initials for Andrews in its result list and narrative and does not
identify the normalized input snapshot. This corroborates the figures, but
does not justify renaming a source candidate, annotating the snapshot as a
recount version, or making a claim about other pending recounts.
