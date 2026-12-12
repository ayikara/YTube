# Antigravity CLI for CME analysts | 30-minute presenter guide

**Opening question** — Within comparable VIX ranges, how did typical displayed ES order book depth change between 2022–23 and 2024 through December 11, 2026?

Show the reference chart. Ask the audience to follow one row from trading days to the percentage beside the dots. Use the terminal for AGY and Colab Enterprise for notebook execution.

## Prepare once inside CME

Use Replace All on each token below in your presenter copy. Keep this file outside the demo folder. The commands assume Bash, AGY already available, and a standalone CME skill folder.

| Token | Enter |
|---|---|
| {{SKILL_DIR}} | Absolute path to the directory containing SKILL.md and its supporting files |
| {{SKILL_NAME}} | Exact YAML name in SKILL.md without the leading slash |
| {{ES_SOURCE}} | BigQuery project.dataset.table or view |
| {{ES_FIELDS}} | Date, daily bid and ask notional column names, scale and filters for one ES row per date, including contract and depth selection |
| {{VIX_PATH}} | CSV location readable by the Colab runtime |
| {{VIX_FIELDS}} | Date column, date format and VIX column. Confirm the assumed daily close |

**Shell A · before each run.** Start in an approved working directory. This creates a fresh folder, writes the analysis brief and prints a launch command for terminal B. Keep A open for the installation step.

```bash
prepare_es_demo() {
  CME_SKILL_DIR='{{SKILL_DIR}}'
  CME_SKILL_NAME='{{SKILL_NAME}}'
  test -r "$CME_SKILL_DIR/SKILL.md" || return 1
  demo_dir=$(mktemp -d "$PWD/es-vix.XXXXXX") || return 1
  cd "$demo_dir" || return 1
  git init -q || return 1
  cat > brief.md <<'BRIEF'
Compare median daily displayed ES depth in USD millions across VIX ranges for Jan 1 2022 through Dec 31 2023 and Jan 1 2024 through Dec 11 2026 inclusive. Use one observation per matched trading date.
BigQuery ES source = {{ES_SOURCE}}
ES fields, scale and filters = {{ES_FIELDS}}
Colab VIX CSV = {{VIX_PATH}}
VIX fields = {{VIX_FIELDS}}
Average daily bid and ask notionals. Draw a horizontal dumbbell chart for <14, 14–16, 16–18, 18–20, 20–23, 23–27, >27. Show change relative to 2022–23. Follow the CME notebook skill. Access market data only in Colab Enterprise.
BRIEF
  printf 'cd %q && agy\n' "$PWD"
}
prepare_es_demo
```

**Rehearse twice.** First, complete the entire workflow in CME. Record the approved notebook transfer action, interview wording and actual outputs. Save the reviewed requirement, spec, executed notebook and PNG outside the project. Then time a second pass from a fresh folder. Keep those saved results open during the event.

**Presentation rule** — Paste one block at a time. Wait for the prompt to return. Review any enterprise permission prompts. AGY questions and timing can vary. Use the saved checkpoints below to stay on schedule.

## 00–04 | CLI basics

**Say** “The shell starts the program. Inside AGY I can ask a question in plain English or use a slash command.”

**Shell B** — Open a second terminal on the same machine. Paste the complete line printed by A, starting with `cd` and ending in `&& agy`. All AGY blocks go into B.

**AGY**

```text
/help
```

Close the help panel using the displayed shortcut. Point out skills, planning and review.

```text
Read brief.md. In three bullets, tell me the business question, the two inputs and what one row represents after the join. Do not modify files or access either data source.
```

**Check** — BigQuery ES, CSV VIX, one matched trading day. Ask why a duplicate date might change the median.

## 04–09 | Install and invoke the existing CME skill

**Say** “The team has already documented how a notebook should read data and format a chart. We can reuse those instructions.”

**Shell A** — Show the name and description. Copy the entire folder into the project.

```bash
sed -n '1,18p' "$CME_SKILL_DIR/SKILL.md"
mkdir -p .agents/skills
target=".agents/skills/$CME_SKILL_NAME"
if test -e "$target"; then
  echo "Skill folder already present"
else
  cp -R "$CME_SKILL_DIR" "$target"
fi
cmp "$CME_SKILL_DIR/SKILL.md" "$target/SKILL.md" && echo "Skill file verified"
```

**AGY** — Submit separately. Close the skills list after checking the name and workspace location.

```text
/skills reload
```

```text
/skills
```

```text
/{{SKILL_NAME}} Read brief.md and summarize one required data access pattern and one visualization rule from this skill. Cite the relevant skill file for each. Only summarize. Do not create files or query data.
```

**Check** — Match the statements to the skill. If discovery fails during rehearsal, verify the exact case of SKILL.md and the folder depth, then restart AGY in the same directory. At minute 9 live, show the saved skill response if necessary and use the validated notebook later.

## 09–16 | Create the requirement and technical spec

**09–11 · AGY** — Start with what the analyst needs.

```text
Read brief.md. Write only REQUIREMENTS.md, under 180 words, for a market analyst. State the question, periods, units, expected chart and table, and measurable acceptance criteria. Leave two decisions open for review: exact VIX cutoffs and unmatched dates. Do not write code. Print the document.
```

**11–14 · AGY** — Explain that /plan produces a reviewable proposal and /grill-me interviews the analyst.

```text
/plan /grill-me Read REQUIREMENTS.md and brief.md. Ask only the two unresolved questions, first VIX boundaries and then unmatched dates, one at a time. After my answers, propose a technical specification for Colab Enterprise using the {{SKILL_NAME}} skill. Cover field mapping, one-row-per-day selection, units, validation, chart and acceptance tests. Stop for review before implementation.
```

**Paste for boundaries** — Use free text if the choices differ. This proposed convention places exactly 27 in the penultimate band.

```text
Use full precision. The bands are x < 14, 14 <= x < 16, 16 <= x < 18, 18 <= x < 20, 20 <= x < 23, 23 <= x <= 27, and x > 27. Reject missing or nonfinite VIX values before bucketing.
```

**Paste for dates**

```text
Normalize both trading dates, check nulls and uniqueness after filters, and stop on duplicate keys. Report ES-only and VIX-only dates and counts separately. Use only matched dates in a one-to-one join. Never fill missing days. Give each matched day equal weight.
```

**14–16 · AGY** — Review the cutoff and denominator. If still in plan mode, use Shift+Tab until default mode appears. Submit this after reviewing the proposal.

```text
Save the agreed answers in REQUIREMENTS.md and write TECH_SPEC.md from the reviewed plan. Only edit those two documents. Include daily depth = (bid + ask) / 2 in consistent notional units, conversion to USD millions exactly once, median across days per period and bucket, and percent change = 100 * (later / earlier - 1). Show day counts. Mark missing comparisons and zero baselines as unavailable. Print the test cases and expected results. Stop before coding.
```

**Checkpoint** — If time runs short, give both answers together. At minute 16 show the reviewed rehearsal spec if needed. If the live documents are incomplete, explain the next prompt using the saved notebook.

## 16–22 | Develop and review the notebook

**Say** “I’m giving AGY a specific deliverable and a way to verify its work. The data checks run in Colab.”

**AGY**

```text
/goal Create only es_vix_depth.ipynb following REQUIREMENTS.md, TECH_SPEC.md, brief.md and the installed {{SKILL_NAME}} skill. Use short Markdown explanations and readable Python. Put configuration first. Include read-only, date-filtered BigQuery SQL and the CSV reader for Colab. Add executable tests before data access using synthetic inputs for duplicate dates, all cutoffs, 27.01, a zero baseline and a move from 10 to 8 million. Use the same functions for tests and analysis. Include join diagnostics, a seven-row table with both day counts, both medians and percent change, and a horizontal dumbbell chart from that table, highest VIX at top. Use a neutral title and USD millions. Export a slide-ready PNG. Independently recompute the 18–20 row from matched daily records using direct numeric filters and statistics.median. Assert agreement before rounding. Handle missing groups explicitly. Verify notebook JSON and Python syntax locally and report checks performed. Leave BigQuery, CSV and Colab execution for the presenter. Finish when the notebook exists and local verification is reported.
```

**While AGY works**, ask “If the baseline is $10 million and the later median is $8 million, what percentage should we print?” Expected answer **−20%**.

**AGY** — Once the prompt returns, inspect changes.

```text
/diff
```

If notebook JSON is difficult to read, close the viewer and paste this.

```text
Read es_vix_depth.ipynb without executing it. Show the exact SQL filter, date join, bucket logic, units conversion and percentage formula with cell numbers. Flag any difference from TECH_SPEC.md.
```

**At minute 22**, switch to Colab. If generation or transfer is still running, say “I’ll use the notebook from rehearsal for the data checks.”

## 22–30 | Run, validate and explain in Colab Enterprise

**22–24** — Open the notebook using the rehearsed CME transfer route. Confirm the table, CSV location, scale and date range. Run all cells from a fresh runtime. If the query is pending at minute 25, identify and show the previously executed copy.

**24–26** — Show the tests. Ask which bands contain 27.00 and 27.01.

| Input or check | Expected result |
|---|---|
| 13.99, 14, 16, 18, 20, 23, 27, 27.01 | <14, 14–16, 16–18, 18–20, 20–23, 23–27, 23–27, >27 |
| Duplicate VIX date in test data | Test passes when the join rejects the duplicate |
| Earlier 10, later 8 | −20% |
| Earlier zero or missing comparison | Percentage unavailable |
| Coverage | Matched days plus each source’s unmatched days reconcile to that source’s filtered dates |
| Bucket counts | Counts sum to matched days in each period |

**26–28** — Compare the independent 18–20 calculation to the table and chart. If that row lacks a valid comparison, use a populated row checked during rehearsal. The average combines the two sides of the book within a day. The median summarizes days within a range.

**28–30** — Show the PNG. Complete this sentence during rehearsal using actual results.

> On days when VIX was at least 18 and below 20, median displayed ES depth moved from $___ million across ___ days to $___ million across ___ days, a change of ___%. The later sample ends December 11, 2026.

**Close** — “We can trace each dot to a set of trading days and each percentage to two medians. The same notebook skill can support our next analysis.”

## Presenter notes to complete during rehearsal

- [ ] Replace all six tokens. Confirm the skill name, VIX field, ES filters and notional scale.
- [ ] Approved notebook transfer action — ___
- [ ] Actual interview wording and response choices — ___
- [ ] Query duration and total elapsed time — ___
- [ ] Independently checked medians, counts and percentage — ___
- [ ] Verify the PNG against the table. Keep reviewed documents, executed notebook and chart open. Start the live session in a fresh folder.

## Google Antigravity documentation

[CLI commands](https://antigravity.google/docs/cli/reference/) · [Workspace skills](https://antigravity.google/docs/skills/) · [Planning](https://antigravity.google/docs/plan/) · [Interview mode](https://antigravity.google/docs/commands/grill-me/) · [Goal mode](https://antigravity.google/docs/commands/goal/)

