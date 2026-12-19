import math
import unittest
import tempfile
from pathlib import Path
from datetime import date, timedelta
from run import ROOT, csv_rows, fit_case, prices
from check import aggregate


class EventStudy(unittest.TestCase):
    def test_hino(self):
        rows = csv_rows(ROOT / "abnormal_returns.csv")
        events = csv_rows(ROOT / "events.csv")
        self.assertEqual(len(events), 2)
        for event in events:
            for w in (0, 1, 3):
                self.assertEqual(round(aggregate(rows, event["day0"], w), 1),
                                 float(event[f"prior_{w}"]))
        with self.assertRaises(ValueError):
            aggregate(rows[1:], events[0]["day0"], 1)

    def test_known_model(self):
        # Synthetic sessions, alternating market moves, one 5 pp shock.
        dates = [(date(2024, 1, 1)+timedelta(days=i)).isoformat() for i in range(256)]
        market = {dates[0]: 100.0}
        price = 50.0
        lines = ["date,adjusted_close", dates[0]+",50"]
        for i, day in enumerate(dates[1:], 1):
            x = .01 * (-1)**i
            market[day] = market[dates[i-1]] * math.exp(x)
            price *= math.exp(.001 + 1.5*x + (.05 if i == 251 else 0))
            lines.append(f"{day},{price}")
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            (data/"SIM.csv").write_text("\n".join(lines))
            events = [dict(scenario="shock", day0=dates[251], status="test",
                           prior_0="", prior_1="", prior_3="")]
            results, _ = fit_case("SIM", data, events, market, dates)
            self.assertEqual(len(results), 3)
            for r in results:
                self.assertEqual(r["n"], 221)
                self.assertAlmostEqual(r["alpha"], .001)
                self.assertAlmostEqual(r["beta"], 1.5)
                self.assertAlmostEqual(r["car_pp"], 5)
            del market[dates[10]]
            with self.assertRaises(ValueError):
                fit_case("SIM", data, events, market, dates)

    def test_bad_prices(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"bad.csv"
            for value in ["NaN", "0", "-1", "1\n2022-03-04,5"]:
                path.write_text("date,close\n2022-03-04,"+value)
                with self.assertRaises(ValueError):
                    prices(path, "close")
