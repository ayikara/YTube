# Antigravity CLI for CME analysts | Demo recommendations

**30-minute presenter-led session** · Use AGY in the terminal to develop the notebook. Run it in Colab Enterprise.

Open with the reference chart and ask, “Within the same VIX range, how did typical displayed ES depth change between 2022–23 and 2024 through December 11, 2026?” Follow the 18–20 row from source data to the percentage beside the dots.

## Prepare three files and introduce them one at a time

This version of the demo replaces the rehearsal guide’s single `brief.md` with two short documents. Keep the existing CME skill in its own folder. Show analysts how each file answers a different question.

| File | Question | When to show it |
|---|---|---|
| `BUSINESS_REQUIREMENT.md` | What are we trying to find out? | Start with the chart and a draft requirement. |
| `DATA_DICTIONARY.md` | Which data should we use and what does each field mean? | Show the source mapping before asking AGY to plan. |
| `.agents/skills/<skill-name>/SKILL.md` | How does CME expect the notebook to access data and present results? | Install the complete approved skill folder and show one rule. |

Keep the first two documents in the project root. Keep the presenter notes and saved rehearsal outputs outside the live project. During the session, have AGY finalize the requirement, produce `TECH_SPEC.md` for review, then create `es_vix_depth.ipynb`.

## 1. Draft the business requirement

Copy this block into `BUSINESS_REQUIREMENT.md`. Leave two decisions open so analysts can see how the interview changes the specification.

```markdown
# ES order book depth by VIX range

Compare Jan 1, 2022 through Dec 31, 2023 with Jan 1, 2024 through
Dec 11, 2026, inclusive. Use one observation per matched trading date.

Calculate daily ES depth as (daily average bid notional + daily average
ask notional) / 2. Express the result in USD millions.

Group trading days by daily VIX using the seven ranges in the reference
chart, from <14 through 14–16, 16–18, 18–20, 20–23, 23–27 and >27.

For each range, report both periods’ median daily depth and day counts.
Calculate percentage change relative to the 2022–23 median.

Produce a horizontal dumbbell chart with the highest VIX range at the
top. Use a neutral title and export a PNG for Google Slides.
Base the conclusion on the calculated values.

## Decisions to resolve
- Which range includes a value exactly on a cutoff?
- How should the analysis handle dates found in only one source?
```

## 2. Complete the data dictionary inside CME

Copy this block into `DATA_DICTIONARY.md`. Replace the bracketed entries before rehearsal. Use the actual source definitions, including any contract, session and depth filters already applied by the view.

```markdown
# ES and VIX inputs

## ES daily depth from BigQuery
- Fully qualified table or view — [project.dataset.table]
- Trading date column and type — [field and type]
- Daily average bid notional — [column]
- Daily average ask notional — [column]
- Stored scale — [USD or USD millions]
- ES product, contract selection and roll rule — [definition or filters]
- Session and order book levels — [definition or filters]
- Expected result after selection — one ES row per trading date

## Daily VIX from CSV
- CSV location readable from Colab Enterprise — [path]
- Date column and date format — [field and format]
- Daily VIX value — [field and definition, confirm whether daily close]
- Expected result — one VIX row per date
```

**Teaching point** — Ask which file to edit if the CSV column changes. The data dictionary holds that mapping. The research question stays the same.

## 3. Install and verify the notebook skill

Use the existing CME skill and its supporting files. The example assumes a standalone folder. Replace the two quoted values before rehearsal. Run this Bash block from the project root in a second terminal while AGY is open in the first.

```bash
skill_dir='/absolute/path/to/approved/skill-folder'
skill_name='name-from-SKILL-md'
target=".agents/skills/$skill_name"
if test -r "$skill_dir/SKILL.md" && ! test -e "$target"; then
  mkdir -p .agents/skills && cp -R "$skill_dir" "$target"
fi
cmp "$skill_dir/SKILL.md" "$target/SKILL.md" && echo "Skill file verified"
```

In AGY, submit `/skills reload` and then `/skills`. Confirm the workspace skill name and location. Replace `<skill-name>` below with the name shown in AGY.

```text
/<skill-name> Summarize one CME data access rule and one visualization rule that apply to this notebook. Identify the source file for each. Only summarize.
```

## 4. Run the 30-minute demo

### 00–04 · Start with the question

Run `agy` in the project root, show `/help`, then paste the following prompt.

```text
Read BUSINESS_REQUIREMENT.md and DATA_DICTIONARY.md. Explain the business question, the two data sources and what one joined row represents in three bullets. Do not change files or query data.
```

### 04–09 · Install the skill

Follow step 3. Ask the audience which parts of the skill they could reuse for a different product.

### 09–16 · Clarify the requirement and review the spec

```text
/plan /grill-me Read BUSINESS_REQUIREMENT.md and DATA_DICTIONARY.md. Ask me about the two open decisions one at a time. Then propose a technical specification using the installed CME notebook skill. Cover field mapping, daily grain, units, joins, chart and acceptance tests. Stop for review before coding.
```

**Suggested answers** — Paste each answer when the corresponding question appears.

```text
Use unrounded VIX values. Use x < 14, 14 <= x < 16, 16 <= x < 18, 18 <= x < 20, 20 <= x < 23, 23 <= x <= 27, and x > 27. Reject missing and nonfinite values.
```

```text
Check that both date keys are present and unique after selection. Stop on duplicate dates. Report unmatched dates separately for each source. Use only matched dates in a one-to-one join. Give each day equal weight.
```

Review the proposed method. Return to default mode if needed, then paste this prompt.

```text
Record the agreed decisions in BUSINESS_REQUIREMENT.md and save the reviewed design as TECH_SPEC.md. Include tests for exact boundaries, duplicate dates, missing groups and a zero baseline. Show the test expectations and stop before coding.
```

### 16–22 · Develop the notebook

```text
/goal Create es_vix_depth.ipynb using the reviewed TECH_SPEC.md, BUSINESS_REQUIREMENT.md, DATA_DICTIONARY.md and the installed CME notebook skill. Include configuration, synthetic tests, read-only BigQuery SQL, CSV loading, join diagnostics, a seven-row summary and a dumbbell chart exported as PNG. Apply the USD millions conversion exactly once if needed. Calculate 100 * (later median / earlier median - 1). Mark undefined comparisons unavailable. Independently recompute the 18–20 row from matched daily records with direct numeric filters and statistics.median. Check notebook structure and Python syntax locally. Leave all market data access for Colab Enterprise. Report what was verified and what remains to run.
```

Use `/diff` to review changes. Point out the date filter, the calculation, and the tests.

### 22–30 · Validate and explain

Run the notebook in Colab Enterprise. Check that duplicate dates trigger a failure, 27.00 belongs to 23–27 and 27.01 belongs to >27. Confirm that the day counts add up to the matched dates in each period. A synthetic move from $10 million to $8 million should display −20%.

Compare the independently calculated 18–20 medians with the table and the chart. End by stating the two medians, the number of days behind each dot and the percentage change. Use another populated row if needed.

## Rehearsal checklist

- [ ] Confirm the VIX field, source units, ES selection rules and the proposed cutoff convention.
- [ ] Replace all placeholders and test the skill invocation in the CME CLI.
- [ ] Complete one end-to-end run. Save the actual interview answers, reviewed documents, executed notebook and PNG.
- [ ] Time a second run in a fresh folder. Practice the approved transfer into Colab Enterprise.
- [ ] At minute 16, use the saved spec if the interview runs long. At minute 22, switch to the executed rehearsal notebook if generation or transfer is incomplete. Tell the audience when you switch.

## Google documentation

[CLI commands](https://antigravity.google/docs/cli/reference/) · [Skills](https://antigravity.google/docs/skills/) · [Interview mode](https://antigravity.google/docs/commands/grill-me/) · [Planning](https://antigravity.google/docs/plan/) · [Goals](https://antigravity.google/docs/commands/goal/)

