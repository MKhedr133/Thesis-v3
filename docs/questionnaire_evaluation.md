## Questionnaire evaluation

Use the Microsoft Forms Excel export to generate descriptive results. The script does not use or change any difficulty prediction model. It validates the rating scales, question order and response IDs before generating figures.

The export repeats three rating questions without naming the interfaces. Check the original form and supply the interface names in their actual section order. Do not infer this order from the results.

Run from the repository root with the existing development dependencies installed:

```powershell
python python/questionnaire_evaluation.py 'private/questionnaire.xlsx' --interface-order 'SHAP' 'Decision tree & Mamdani' 'Fuzzy C-means & Sugeno'
```

The order above is an example, not a verified mapping. The default output directory is `outputs/questionnaire_evaluation`. The five figures and a combined three-panel figure (Questionnaire_boxplots) are saved as PDF, PNG and SVG. Each dot shows one rating. The axis starts at 0, but only 1–5 are valid responses. The boxes span the middle 50% of ratings. Whiskers extend to observations within 1.5 interquartile ranges. Dots include outliers. CSV summaries include counts, mean, median and sample standard deviation. Preference percentages use respondents as the denominator; respondents may select more than one option. For amount of information, 3 means about right, so a higher average is not necessarily better. Ratings are ordinal and the averages are descriptive.

Open answers are exported to a local JSON file for manual coding. They may contain identifying information even though account fields are omitted. Review the answers separately, define the coding rules and record the reason for each code before reporting theme counts. Do not commit the workbook, free text, provenance or generated results. The script uses the existing Matplotlib and openpyxl dependencies.

Run the synthetic tests with `python -m unittest discover -s tests -p 'test_questionnaire_evaluation.py'`.
