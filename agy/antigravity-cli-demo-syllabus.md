# Antigravity CLI for CME data analysts

**30-minute presenter-led demo**

Use Antigravity CLI (`agy`) to turn a chart request into a written requirement, a technical spec, and a validated Python notebook. The notebook runs in CME’s Colab Enterprise environment and compares median ES order book depth across seven VIX ranges for **2022–23** and **January 2024 through December 11, 2026**.

**Audience** · Analysts with basic Python and SQL who already use LLMs, NotebookLM, or Google Slides. AGY is already available in the enterprise environment.

## Learning objectives

By the end, analysts should be able to:

- Start `agy` in a project folder, give it relevant files, and review its changes from the terminal.
- Install and verify an existing CME notebook skill, then invoke it by name.
- Use `/grill-me` to clarify a requirement, `/plan` to review a technical spec, and `/goal` to implement it against explicit acceptance criteria.
- Run the notebook in Colab Enterprise and trace a chart label back to the data.

## Syllabus

| Time | Topic | What the presenter shows |
|---|---|---|
| 0–4 min | **CLI basics** | Launch `agy` from the prepared project folder. Show the shell command, the interactive prompt, and `/help`. Ask AGY to read the analysis brief and identify the two data inputs. |
| 4–9 min | **Install the CME notebook skill** | Show the existing `SKILL.md` and any files it references. Copy the full skill folder into `.agents/skills/`, run `/skills reload`, confirm it appears in `/skills`, and invoke it with its slash command. |
| 9–16 min | **Turn a request into a technical spec** | Start with “Recreate this ES depth comparison using CME data.” Use `/plan /grill-me` so AGY interviews the presenter before drafting the spec. Paste rehearsed answers about VIX boundaries and unmatched dates. Review the proposed inputs, calculations, outputs, and checks. |
| 16–22 min | **Develop with `/goal`** | Give AGY the reviewed spec and explicit completion criteria. Have it apply the CME skill to create the `.ipynb` with the approved BigQuery access pattern and chart conventions. Review the changed files with `/diff` in the terminal. |
| 22–30 min | **Run, validate, and explain** | Run the notebook in Colab Enterprise. Review unmatched dates and day counts, show the rehearsed result of a VIX boundary test, and independently verify one chart percentage against the summary table. End with the chart formatted for Google Slides. |

For a standalone `SKILL.md`, install the skill in the workspace at `.agents/skills/<skill-folder>/SKILL.md`. If CME distributes it as an AGY plugin bundle, rehearse the approved `agy plugin install` command instead. The AGY portion takes place in the terminal. [Google’s guide to agent skills](https://antigravity.google/docs/skills/)

## Analysis the notebook will implement

1. **Load and join.** Read daily average ES bid and ask depth in USD notional from BigQuery and daily VIX from CSV. Verify that each input has one row per trading date before joining and report unmatched dates.
2. **Calculate and bucket.** Compute daily ES depth as `(daily average bid depth + daily average ask depth) / 2`. Assign each matched day to one of the reference chart’s seven ranges, from `<14` through `>27`. Document exactly where values on a boundary, such as `27.0`, belong.
3. **Summarize and plot.** Calculate median daily ES depth and the matched-day count for each period and VIX range. Plot both medians on a horizontal dumbbell chart in USD millions. Label the percentage change relative to the 2022–23 median. Report empty buckets and leave the percentage undefined if the baseline median is zero.
4. **Explain the result.** Use a neutral chart title and let the CME data determine whether depth rose or fell within each VIX range.

## Rehearsal before the live session

- Gather the existing CME skill folder or its approved internal location, the BigQuery table or view and its date, bid, and ask columns, and the VIX CSV header. Confirm that the VIX value is the daily close, which is the working assumption.
- Build and validate the notebook end to end in the CME environment. Rehearse the skill installation and verify that AGY discovers and applies it.
- Capture the exact terminal commands, prompts, interview answers, and expected outputs in a presenter script for copy-and-paste delivery.
- Time the BigQuery query and a notebook run from a fresh Colab runtime. Keep the validated notebook and rendered chart ready so the session can continue on schedule if a live step runs long.

## AGY documentation

- [CLI command reference](https://antigravity.google/docs/cli/reference/)
- [Requirements interview with `/grill-me`](https://antigravity.google/docs/commands/grill-me/)
- [Implementation planning with `/plan`](https://antigravity.google/docs/plan/)
- [Execution with `/goal`](https://antigravity.google/docs/commands/goal/)
