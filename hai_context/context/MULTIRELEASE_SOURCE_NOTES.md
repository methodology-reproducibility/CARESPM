# Provenance of the additional HAI release contexts

The three additional context files supply documented, normal-operation boiler information for HAI 20.07, 21.03, and 22.04. They are conservative derivatives of the existing curated boiler dictionary. Release availability is verified against the official manual's explicit per-release table; matching tag names alone were not used as evidence of equivalence.

No detector outputs, labels, event targets, event timings, attack descriptions, worked incident examples, or suggested event causes were used to create these contexts. The files contain tag meanings and designed control-loop relationships. They do not encode the answer to a case under evaluation.

## Contents and scope

| Context file | Verified tag roles | Command/feedback pairs | Core loop facts | Scope/interpretation limitations | Total facts |
| --- | ---: | ---: | ---: | ---: | ---: |
| `context_hai_20_07_boiler.json` | 23 | 6 | 9 | 3 | 41 |
| `context_hai_21_03_boiler.json` | 30 | 6 | 9 | 3 | 48 |
| `context_hai_22_04_boiler.json` | 34 | 6 | 9 | 3 | 52 |

All three files exclude the six detailed physical-graph adjacency facts and the detailed digital pressure-control route from the 23.05 context. Every variable's `graph_node` is `null`. No physical graph correspondence is asserted for these older releases. Turbine, water-treatment, and HIL topology are outside the curated context scope.

The six command/feedback pairs concern valves FCV01, FCV02, FCV03, LCV01, PCV01, and PCV02. The nine loop facts cover:

1. Pressure measurement PIT01 and command PCV01D.
2. Pressure measurement PIT01 and command PCV02D.
3. Membership of PCV01D and PCV02D in the same pressure loop.
4. Level measurement LIT01 and command LCV01D.
5. FCV03D information used by the level loop for feedforward compensation.
6. Outflow measurement FT03 and command FCV03D.
7. Temperature measurement TIT01 and command FCV01D.
8. Temperature measurement TIT01 and command FCV02D.
9. FT02 flow information in the inner temperature-control arrangement.

These relationships identify the designed process connections relevant to interpreting numerical evidence. They do not establish which variable initiated an observed departure. Command/feedback disagreement must be evaluated from supplied measurements, rather than inferred from the dictionary.

## Official sources

Each JSON includes source URLs, document SHA256 hashes, immutable repository revisions, and page locators. The hashes below were computed from the downloaded PDF contents.

### M_TAGS: tag meanings and release availability

- Document: official HAI technical manual version 4.0, May 2023.
- Revision: `2a814cebc9a66b06c9e5cd545e2d72e65d383737`.
- Source: [HAI technical manual v4.0](https://github.com/icsdataset/hai/blob/2a814cebc9a66b06c9e5cd545e2d72e65d383737/hai_dataset_technical_details.pdf).
- SHA256: `0668345c4e80331b918fe17c81f8f363b13bd22886831d286e761bc62b71a556`.
- Locator: printed pages 12–13, corresponding to PDF pages 13–14.
- Evidence used: the descriptions, native units, and checkmarks in the separate `20.07`, `21.03`, and combined `22.04/23.05` availability columns. The selected boiler rows were checked visually as well as through extracted text.

The 23 tags common to all three added contexts are:

```text
P1_FCV01D P1_FCV01Z P1_FCV02D P1_FCV02Z
P1_FCV03D P1_FCV03Z
P1_FT01 P1_FT01Z P1_FT02 P1_FT02Z P1_FT03 P1_FT03Z
P1_LCV01D P1_LCV01Z P1_LIT01
P1_PCV01D P1_PCV01Z P1_PCV02D P1_PCV02Z
P1_PIT01 P1_PIT02 P1_TIT01 P1_TIT02
```

HAI 21.03 additionally includes:

```text
P1_PP01AD P1_PP01AR P1_PP01BD P1_PP01BR
P1_PP02D P1_PP02R P1_STSP
```

HAI 22.04 additionally includes:

```text
P1_PIT01_HH P1_SOL01D P1_SOL03D P1_TIT03
```

These are counts within this deliberately selected boiler dictionary, not counts of all variables in the dataset. A documented tag can be absent from a detector's retained feature set; the context selector must still restrict evidence-specific facts to the observed tags available for that report.

### M_LOOPS for HAI 20.07 and 21.03

- Document: official HAI technical manual version 2.0, containing the older releases' control-system description.
- Revision: `eefc0ca0a37455d448b1c9c7e9ecd20eec2d5271`.
- Source: [HAI technical manual v2.0](https://github.com/icsdataset/hai/blob/eefc0ca0a37455d448b1c9c7e9ecd20eec2d5271/hai_dataset_technical_details_v2.0.pdf).
- SHA256: `3933fe6c12bacef143196995e0d557f8d5a27cd079ecfd904aba0e03e246426b`.
- Locator: printed pages 5–6, corresponding to PDF pages 7–8, normal boiler descriptions and Figures 4–7.
- Evidence used: the pressure, level, flow-rate, and temperature relationships listed above. These are verified in this historical manual, independently of the detailed graph files released with HAI/HAIEnd 23.05.

### M_LOOPS for HAI 22.04

- Document: official HAI technical manual version 3.0.
- Revision: `caabceb2fa325a31f3b8a4025fdb85f01188999c`.
- Source: [HAI technical manual v3.0](https://github.com/icsdataset/hai/blob/caabceb2fa325a31f3b8a4025fdb85f01188999c/hai_dataset_technical_details_v3.0.pdf).
- SHA256: `c45bb223967898dc533ae887e9b0454b3a26086a3e048595279e4df27b1a3026`.
- Locator: printed pages 7–8, corresponding to PDF pages 8–9, normal boiler descriptions and Figures 4–7.
- Evidence used: the same nine pressure, level, flow-rate, and temperature facts. The additional cooling-control description was not incorporated into the selected context.

The v4.0 manual also states on printed page 1 that HAI 23.05 and 22.04 share the same experimental configuration. Despite that supporting statement, this extension uses the independently documented v3.0 loop descriptions for 22.04 and does not transfer the detailed 23.05 graph facts.

## Existing HAI 23.05 context

The original `context_hai_23_05_boiler.json` was not edited. Its SHA256 is:

```text
659e6a333280915c9ee5f5ecdf61170ead9e9470904bfed8bb83511791a373b4
```

Its existing detailed graph facts remain part of that original context, with their original provenance. The three added files have intentionally narrower topology coverage. This difference must remain visible in evaluation rather than being presented as identical contextual information across releases.

## Matched reporting and coverage

For a case, the numerical evidence must remain identical across `template_numeric`, `template_context`, `llm_numeric`, and `llm_context`. The two context conditions must receive the same release-specific context selection. Comparisons of report quality should be paired within the same cases and summarized by release before combining releases.

Report the availability of mapped variables and applicable relations. A report with no verified mapped boiler variables has little opportunity to benefit from this context. Unmapped variables must remain unidentified, and missing context is not evidence that a variable lacks a physical role or connection. The dictionary does not support claims of verified turbine or water-treatment interpretation.

## Validation

The added files were checked with the existing closed-schema `load_context` validator. Validation checks include exact release matching, source references, unique fact identifiers, and valid tag references. Wrong-release loads must fail. The counts in the contents table were checked explicitly. All `graph_node` entries are `null`, and no detailed graph source or graph-derived fact is present. The original 23.05 file's bytes were compared before and after creating the new contexts.

Schema validation checks structure and references; the manual review described above establishes the provenance of the curated normal-operation statements.
