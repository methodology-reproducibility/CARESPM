# Verified HAI 23.05 boiler context

This folder contains normal-system documentation, not event answers. The reporting
runner uses `context_hai_23_05_boiler.json`; it does not pass this note, the original
manual, or the optional full topology snapshot to a reporting model.

## Provenance and scope

All source files were read from the official `icsdataset/hai` repository, pinned
to commit `2a814cebc9a66b06c9e5cd545e2d72e65d383737`:

https://github.com/icsdataset/hai/tree/2a814cebc9a66b06c9e5cd545e2d72e65d383737

The technical manual is version 4.0 (May 2023). Its SHA-256 is
`0668345c4e80331b918fe17c81f8f363b13bd22886831d286e761bc62b71a556`.
The curated facts use printed pages 7-8 for normal boiler control loops and
printed pages 12-13 for variable descriptions. The graph-scope facts use only
the general descriptions on printed pages 42-43. Each context source retains
its immutable URL, locator, revision, and hash. A hash is a provenance record,
not a guarantee that a source is physically complete or free of typographical
errors.

The official manual also contains detailed attack scenarios, target variables,
timetables, and worked propagation examples. Those materials are **excluded**
from the reporting context. Do not feed the complete manual to the reporter.
Neither reports nor prompts should receive the event truth table.

The public graph files cover the **boiler subsystem**. They distinguish digital
control-signal flow from physical energy/component interactions. An edge or
reachable path describes a documented possible relationship; it does not prove
an initiating cause in a particular event. No turbine or water-treatment graph
has been inferred or manufactured.

## Exact column names matter

The training CSV header was checked from the pinned official release:

https://media.githubusercontent.com/media/icsdataset/hai/2a814cebc9a66b06c9e5cd545e2d72e65d383737/hai-23.05/hai-train1.csv

Only the header was read, not the labeled test data. SHA-256 of the exact header
bytes, including its CRLF terminator:
`6126df267dee20ccaa052673f3f02c23660074aec79a01c4b302b253126e3d92`.
`hai_23_05_observed_columns.txt` lists that header's measurement columns in order.

The actual 23.05 CSV does **not** contain the older `P1_B2016`, `P1_B3004`, or
`P1_B3005` names. It contains columns such as `x1001_15_ASSIGN_OUT` instead.
Those names have not been silently aliased to the older setpoints. A successful
column-name match is required; the code makes no positional assumption.

The context covers 34 observed boiler variables. It deliberately leaves these
cooling-related columns unmapped because their roles/units or aliases are not
unambiguously reconciled across the available descriptions:

- `P1_PP04`
- `P1_PP04D`
- `P1_PP04SP`

Other process columns and the `x100...` internal-logic columns also remain
unmapped in this compact boiler study. This is recorded as missing context,
not treated as absence of an anomaly. `P1_TIT03` has a documented measurement
role but no assumed graph-node alias. The special `P1_PIT01_HH` descriptor is
retained without inventing an operational severity label or event threshold.

Raw `P1_FT01`, `P1_FT02`, and `P1_FT03` are flow-related measurements whose
documented raw unit is `mmH2O`; their `Z` variants are converted flow in litres
per hour. Do not attach engineering units to standardized attribution channels,
normalized slopes, or monitoring scores.

## Included files

- `context_hai_23_05_boiler.json`: the closed-schema context used by the runner.
  It contains 34 tag mappings, 59 short role/relation/scope facts, and five source
  records. Relations are selected only if all of their named tags are available
  in the caller's requested vocabulary.
- `boiler_topology_verified.json`: an optional offline snapshot of node IDs and
  directed adjacencies from eight official graph files. It is useful for figure
  construction and auditing but is **not automatically sent to the reporter**.
  The seven digital files use Python-literal syntax despite their `.json`
  extension; they were safely parsed with `ast.literal_eval` and normalized to
  real JSON. Node fields that repeat an entire tuple of attributes on every
  physical node were excluded instead of being interpreted as per-node values.
- `hai_23_05_observed_columns.txt`: the verified release header, excluding the
  timestamp column. This is an audit reference, not a required feature set.

## Before using a custom context

Use release-specific documentation and verify exact feature names. Keep the
closed schema in `carespm_context/context.py`; a release mismatch or unknown
field raises an error. Its structural checks reject additional label/scenario
fields and common explicit scenario IDs, but cannot prove that arbitrary prose
is free of answer leakage. A human must review replacement prose.

Freeze the custom file before evaluating reports. Include only normal roles,
units, relationships, and operating constraints whose sources are identified.
Remove event IDs, target descriptions, attack times, case-specific mechanisms,
and worked examples that reveal the event under evaluation. Retain hypotheses
as hypotheses, and treat unmapped variables explicitly as unmapped.
