import unittest
from html.parser import HTMLParser
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class IdCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if attributes.get("id"):
            self.ids.append(str(attributes["id"]))


class DashboardStaticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.html = (ROOT / "services" / "dashboard" / "static" / "index.html").read_text(encoding="utf-8")
        cls.parser = IdCollector()
        cls.parser.feed(cls.html)

    def test_html_ids_are_unique(self) -> None:
        self.assertEqual(len(self.parser.ids), len(set(self.parser.ids)))

    def test_required_dashboard_elements_exist(self) -> None:
        required = {
            "map",
            "scenario-select",
            "sensor-table",
            "show-source",
            "show-prediction",
            "model-select",
            "model-table",
            "metric-error",
            "detail-prediction",
            "detail-model",
            "auto-refresh",
            "status",
        }
        self.assertTrue(required.issubset(set(self.parser.ids)))

    def test_dashboard_uses_local_api(self) -> None:
        self.assertIn("/api/config", self.html)
        self.assertIn("/api/scenarios?limit=30", self.html)
        self.assertIn("/api/scenarios/${scenarioId}", self.html)

    def test_dashboard_renders_ml_prediction(self) -> None:
        self.assertIn("prediction-marker", self.html)
        self.assertIn("prediction.error_m", self.html)
        self.assertIn("drawPredictions", self.html)

    def test_dashboard_supports_visual_model_comparison(self) -> None:
        self.assertIn("Todos los modelos", self.html)
        self.assertIn("extra_trees", self.html)
        self.assertIn("random_forest", self.html)
        self.assertIn("linear_regression", self.html)
        self.assertIn("area_center", self.html)


if __name__ == "__main__":
    unittest.main()
