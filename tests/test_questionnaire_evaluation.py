"""Synthetic-only tests for questionnaire analysis."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from questionnaire_evaluation import METHODS, PREFIXES, SCALES, read_export, run, score, summary


def fixture(path, bad_header=False, duplicate=False):
    book = Workbook()
    sheet = book.active
    headers = ['ID', 'Start time', 'Completion time', 'Email', 'Name', PREFIXES[0],
               *PREFIXES[1:]*3, 'Which of the three', 'What was the main reason', 'What would you change']
    if bad_header:
        headers[9] = 'Wrong question'
    sheet.append(headers)
    for i, rating in enumerate((1, 5), 1):
        answers = [f'{rating}: {SCALES[0][rating-1]}']
        for block in (1, 3, 5):
            answers.extend(f'{block}: {labels[block-1]}' for labels in SCALES[1:])
        sheet.append([1 if duplicate else i, None, None, None, None, *answers,
                      'SHAP;SHAP;Not sure;' if i == 1 else 'SHAP;', '.', 'Example comment'])
    book.save(path)
    book.close()


class QuestionnaireTests(unittest.TestCase):
    def test_summary(self):
        self.assertEqual(summary([1, 3, 5]), [3, 3, 3, 2.0, 1, 0, 1, 0, 1])
        self.assertEqual(summary([3])[3], '')

    def test_reject_wrong_rating(self):
        for value in (None, '6: Very easy', '5: Very difficult'):
            with self.assertRaises(ValueError):
                score(value, SCALES[1])

    def test_order_and_preference_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'synthetic.xlsx'
            fixture(path)
            familiar, ratings, prefs, comments = read_export(path, METHODS[::-1])
            self.assertEqual(familiar, [1, 5])
            self.assertEqual(ratings['SHAP'][0], [5, 5])
            self.assertEqual(prefs['SHAP'], 2)
            self.assertEqual(prefs['Not sure'], 1)
            self.assertEqual(len(comments), 2)
            with self.assertRaises(ValueError):
                read_export(path, [METHODS[0]]*3)

    def test_invalid_layout_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'synthetic.xlsx'
            for kwargs in ({'bad_header': True}, {'duplicate': True}):
                fixture(path, **kwargs)
                with self.assertRaises(ValueError):
                    read_export(path, METHODS)

    def test_generate_all_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'synthetic.xlsx'
            fixture(path)
            out = Path(temp)/'outputs'
            run(path, METHODS, out)
            for ext in ('pdf', 'svg', 'png'):
                self.assertGreater((out / f'Questionnaire_boxplots.{ext}').stat().st_size, 0)
            self.assertEqual(len(list(out.glob('*.png'))), 6)
            self.assertEqual(len(list(out.glob('*.svg'))), 6)
            with (out/'rating_summary.csv').open(encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 10)
            self.assertEqual(rows[1]['mean'], '1')
            self.assertTrue((out/'open_questions_private.json').exists())
            self.assertTrue((out/'provenance.json').exists())


if __name__ == '__main__':
    unittest.main()
