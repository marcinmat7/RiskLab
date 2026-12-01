import unittest
from unittest.mock import patch

from app.main import dataset_date_range


class DateRangeTests(unittest.TestCase):
    def test_full_range_ignores_invalid_and_missing_values(self):
        values = ["2024-06-01"] * 25 + [
            "", "invalid", "31/12/2023", "2025-01-02T12:00:00+02:00"
        ]
        dataset = {"columns": ["time"], "rows": [{"time": value} for value in values]}
        with patch("app.main.get_dataset", return_value=dataset):
            self.assertEqual(dataset_date_range("test", "time"), {
                "min_date": "2023-12-31", "max_date": "2025-01-02"
            })

    def test_no_valid_dates(self):
        dataset = {"columns": ["time"], "rows": [{"time": ""}, {"time": "invalid"}]}
        with patch("app.main.get_dataset", return_value=dataset):
            self.assertEqual(dataset_date_range("test", "time"), {
                "min_date": None, "max_date": None
            })


if __name__ == "__main__":
    unittest.main()
