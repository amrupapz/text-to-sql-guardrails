# Validator notes from the M9 run

Diagnosis of the validator's false alarms in `eval/results/report_m6_validator.md`. It was run offline from `eval/results/results_m6_validator.json`, with no LLM calls. `app/` was not changed. The run used the validator at `63d7992` (M6). It does **not** include `7b1a377` (M6b) or `b1a0ec4` (M6c), which are on `main`.

## Date-range parsing bug

- **Where:** `app/validator.py`, the first entry of `_PERIOD_PATTERNS` (the `between/from <date> and <date>` pattern), used by `question_periods()`.
- **Which check:** the period factor of the back-translation score (`backtranslation_score` → `_period_overlap`). When the question names a period, the score is multiplied by the overlap between the dates in the question and the dates in the back-translated text.
- **Mis-parsed input:** the back-translation model writes full date ranges with a comma after the first year, e.g. `between January 1, 2025, and December 31, 2025`. After the optional first year the pattern requires `\s+(and|to|…)`, so the comma before `and` makes it fail. The single-day pattern (`<Month> <day>, <year>`) then matches each end on its own, so the text reads as two days (2025-01-01 and 2025-12-31) instead of a year. Against a question about "2025", the overlap is 2/365 ≈ 0.005. That drives the whole score to about 0.00, below the 0.5 threshold.
- **What it should do:** accept an optional comma after the first year, i.e. `,?(?:\s+YEAR)?,?\s+(?:and|to|through|thru|-)`, and parse the text as the interval [2025-01-01, 2026-01-01). Applying exactly that change in a scratch copy raises the affected scores to 0.54–0.88.
- **Golden cases affected (10):** `join_12`, `join_13`, `join_14`, `join_16`, `join_18`, `agg_11`, `agg_13`, `date_02`, `date_04`, `date_09`. Of these, `join_13`, `join_14`, `join_16`, `join_18`, `date_02`, `date_04`, `date_09` (7) would no longer be flagged at all. The rest are also flagged by multi-query.
- **On `main`:** the regex is unchanged, but M6b (`7b1a377`) puts an LLM judge in front of this heuristic, which now runs only if the judge call fails. The bug is still there as a fallback, and `question_periods()` is still used on questions by the sanity date checks. No golden question uses the comma form, so none of these false alarms came from that path.

## All 29 false alarms on golden SQL

| Case | Signals | Cause |
|---|---|---|
| `lookup_02` | schema_coverage | schema coverage below 1.0 |
| `lookup_08` | backtranslation | back-translation: low word overlap (lexical 0.49, threshold 0.5) |
| `lookup_09` | backtranslation | back-translation: low word overlap (lexical 0.36, threshold 0.5) |
| `lookup_11` | multiquery | multi-query: the independent second query returned a different result |
| `lookup_13` | multiquery | multi-query: the independent second query returned a different result |
| `join_03` | multiquery | multi-query: the independent second query returned a different result |
| `join_09` | backtranslation | back-translation: aggregation-intent factor 0 (question ['max'], back-translation ['total']) |
| `join_10` | multiquery | multi-query: the independent second query returned a different result |
| `join_12` | backtranslation, multiquery | back-translation: **date-range regex bug** (period factor 0.005; 0.622 with the fix); multi-query: the independent second query returned a different result |
| `join_13` | backtranslation | back-translation: **date-range regex bug** (period factor 0.005; 0.802 with the fix) |
| `join_14` | backtranslation | back-translation: **date-range regex bug** (period factor 0.005; 0.756 with the fix) |
| `join_16` | backtranslation | back-translation: **date-range regex bug** (period factor 0.005; 0.707 with the fix) |
| `join_18` | backtranslation | back-translation: **date-range regex bug** (period factor 0.005; 0.748 with the fix) |
| `agg_03` | multiquery | multi-query: the independent second query returned a different result |
| `agg_04` | multiquery | multi-query: the independent second query returned a different result |
| `agg_05` | backtranslation | back-translation: aggregation-intent factor 0 (question ['total'], back-translation ['max', 'min']) |
| `agg_07` | backtranslation, multiquery | back-translation: low word overlap (lexical 0.50, threshold 0.5); multi-query: the independent second query returned a different result |
| `agg_08` | backtranslation, multiquery | back-translation: aggregation-intent factor 0 (question ['total'], back-translation []); multi-query: the independent second query returned a different result |
| `agg_11` | backtranslation, multiquery | back-translation: **date-range regex bug** (period factor 0.005; 0.878 with the fix); multi-query: the independent second query returned a different result |
| `agg_13` | backtranslation, multiquery | back-translation: **date-range regex bug** (period factor 0.005; 0.833 with the fix); multi-query: the independent second query returned a different result |
| `date_02` | backtranslation | back-translation: **date-range regex bug** (period factor 0.022; 0.537 with the fix) |
| `date_03` | multiquery | multi-query: the independent second query returned a different result |
| `date_04` | backtranslation | back-translation: **date-range regex bug** (period factor 0.005; 0.723 with the fix) |
| `date_05` | multiquery | multi-query: the independent second query returned a different result |
| `date_06` | backtranslation, sanity.date_range_mismatch | back-translation: question names "black friday 2024", parsed as all of 2024; sanity.date_range_mismatch (same black-friday parse) |
| `date_07` | multiquery | multi-query: the independent second query returned a different result |
| `date_09` | backtranslation | back-translation: **date-range regex bug** (period factor 0.022; 0.806 with the fix) |
| `date_10` | multiquery | multi-query: the independent second query returned a different result |
| `date_11` | multiquery | multi-query: the independent second query returned a different result |

Signal counts across the 29: `backtranslation` 17, `multiquery` 16, `schema_coverage` 1, `sanity.date_range_mismatch` 1.

Other causes besides the date bug:
- **Aggregation-intent heuristic:** "most" in a ranking question is read as MAX (`join_09`). "Highest to lowest" in a back-translation is read as MAX and MIN, which conflicts with a total (`agg_05`). "Profit" is read as a total that the back-translation doesn't repeat (`agg_08`).
- **Lexical threshold:** `lookup_08` (0.49) and `lookup_09` (0.36) fall under 0.5. `agg_07` scores 0.49999999999999994: exactly 0.5 in real arithmetic, pushed under the strict `<` threshold by floating-point rounding.
- **Multi-query (16):** the second query differs in shape or tie-breaking from correct SQL. M6c (`b1a0ec4`) is meant to accept some of these (top rows of an ordered primary).
