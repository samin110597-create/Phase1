import unittest
from unittest.mock import patch
import qstate_client as client


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.bars = [dict(ts=i, end_ts=i+1, complete=True, open=10, high=11, low=9, close=10)
                     for i in range(1, 82)]
        self.saved = dict(symbol="ABC", timeframes={"1D": {"bars": self.bars}},
                          quote=dict(price=10, as_of=80, provider="fixture"))

    def read(self, url, timeout):
        if "/data/raw/" in url:
            return self.saved
        raise OSError("service unavailable")

    def snapshot(self):
        with patch.object(client, "_get", self.read):
            return client.canonical_snapshot("abc")

    def test_outage(self):
        x = self.snapshot()
        self.assertEqual(x["status"], "ARCHIVED")
        self.assertEqual(x["reference_quote"]["status"], "ARCHIVED")
        self.assertEqual(x["last_bar_end"], 82)
        self.assertEqual(x["production_weight"], 0)

    def test_wrong_symbol(self):
        self.saved["symbol"] = "XYZ"
        self.assertEqual(self.snapshot()["status"], "UNAVAILABLE")

    def test_bad_rows(self):
        for change in ({"complete":False}, {"end_ts":1e12}, {"high":5}, {"ts":1}, {"low":float("nan")}):
            with patch.dict(self.bars[-1], change):
                self.assertIsNone(self.snapshot()["market"]["primary"])

    def test_api_path(self):
        def read(url, timeout):
            if "/v1/quote?" in url:
                return dict(symbol="ABC", price=15, as_of=10, cross_validation={"status":"DISAGREE"})
            if "/v1/market?" in url:
                return dict(symbol="ABC", requested_timeframe="1D", primary={"bars":self.bars})
            return {"status":"OK"}
        with patch.object(client, "_get", read):
            x = client.canonical_snapshot("abc")
        self.assertEqual(x["status"], "API_SERIES")
        self.assertEqual(x["reference_quote"]["status"], "UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
