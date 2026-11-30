"""Tests for tools/status_card.py. Run: python3 -I -m unittest discover -s tools -p 'test_*.py'"""
import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import status_card

DATA = {"title": "T", "date": "2000-01-01", "revision": "abc1234", "stages": [
    {"title": "A", "status": "ok"},
    {"title": "B & C", "bars": [{"label": "x", "done": 1, "total": 4}],
     "total": {"label": "all", "done": 1, "total": 4}, "note": "n"}]}


class StatusCard(unittest.TestCase):
    def test_valid_xml_with_figures(self):
        svg = status_card.render(DATA)
        ET.fromstring(svg)
        self.assertIn("25.0%", svg)
        self.assertIn("B &amp; C", svg)
        self.assertIn("revision abc1234", svg)
        self.assertIn("prefers-color-scheme:dark", svg)

    def test_forced_dark_has_no_media_query(self):
        self.assertNotIn("prefers-color-scheme", status_card.render(DATA, dark=True))

    def test_zero_total(self):
        self.assertEqual(status_card.pct(0, 0), 0.0)

    def test_committed_card_is_current(self):
        root = Path(__file__).resolve().parent.parent
        data = json.loads((root / "docs/status.json").read_text(encoding="utf-8"))
        self.assertEqual((root / "docs/status-pipeline.svg").read_text(encoding="utf-8"),
                         status_card.render(data), "rerun tools/status_card.py")


if __name__ == "__main__":
    unittest.main()
