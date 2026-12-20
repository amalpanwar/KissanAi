import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

from app.guide_composer import compose_seed_rate, compose_sentence, water_schedule
from app.guide_operations import compose_operation
from app.structured_crop_guide import Section, render_guide


class GuideCompositionTests(unittest.TestCase):
    def test_dates_and_rates_retain_values(self):
        self.assertIn("15 अक्टूबर से नवंबर के पहले सप्ताह तक",
                      compose_sentence("Ideal sowing time is 15th October to 1st week of November."))
        self.assertIn("100 किग्रा/हेक्टेयर", compose_seed_rate("100 kg/ha"))
        self.assertIsNone(compose_seed_rate("100 kg/ha for hybrids only"))

    def test_operation_retains_conditions_and_amounts(self):
        result = compose_operation(
            "Apply farmyard manure at 12.5 t/ha or compost 25 t/ ha or filter press mud "
            "at 37.5 t/ha before the last ploughing under gardenland conditions."
        )
        for value in ("12.5", "25", "37.5", "अंतिम जुताई", "गार्डनलैंड"):
            self.assertIn(value, result)
        self.assertIsNone(compose_operation("Apply farmyard manure at 12.5 t/ha only if the soil is dry."))

    def test_water_stages_are_individual_points(self):
        points, rest = water_schedule(
            "I = Immediately after sowing II = Crown root initiation : 15-20 days after sowing "
            "III= Active tillering stage : 35-40 days after sowing "
            "IV= Flowering stage : 50-55 days after sowing "
            "V= Grain filling stage : 70-75 days after sowing"
        )
        self.assertEqual(len(points), 5)
        self.assertIn("15-20 दिन बाद", points[1])
        self.assertIn("70-75 दिन बाद", points[4])
        self.assertIn("@@WATER_STAGES@@", rest)

    def test_untranslated_prose_stays_in_evidence(self):
        sections = [
            Section("soil", "FIELD PREPARATION",
                    "Plough twice with an iron plough and two to three times with cultivator "
                    "and prepare the land to a fine tilth.", 7, 7),
            Section("water", "WATER MANAGEMENT", "An unfamiliar irrigation instruction.", 8, 8),
        ]
        with patch("app.hindi_translation._setting", return_value=""):
            result = render_guide("गेहूं", sections)
        self.assertIn("### 1. खेत की तैयारी", result["answer"])
        self.assertIn("PDF पृष्ठ 7", result["answer"])
        self.assertNotIn(sections[1].text, result["answer"])
        self.assertEqual(result["guide_evidence"][1]["text"], sections[1].text)
        self.assertEqual(result["translation"]["status"], "partial")

    @unittest.skipUnless(importlib.util.find_spec("pypdf") and
                         Path("data/raw/Crop Production guide.pdf").exists(),
                         "PDF dependency or production guide unavailable")
    def test_real_wheat_guide_includes_distinct_operations(self):
        from app.crop_guide import _guide_source_pages
        from app.structured_crop_guide import extract_sections
        pages, start, end = _guide_source_pages("Wheat")
        sections, method = extract_sections(pages, start, end, "गेहूं की खेती कैसे करें")
        with patch("app.hindi_translation._setting", return_value=""):
            result = render_guide("गेहूं", sections, method)
        for text in ("100 किग्रा/हेक्टेयर", "20 cm", "5 cm", "15-20 दिन बाद",
                     "35-40 दिन बाद", "50-55 दिन बाद", "70-75 दिन बाद",
                     "80:40:40", "Carbendazim", "कटाई और बाद की तैयारी",
                     "### खाद, उर्वरक और रसायन"):
            self.assertIn(text, result["answer"])
        self.assertTrue(any(s["heading"] == "SEED RATE" for s in result["guide_evidence"]))

    @unittest.skipUnless(importlib.util.find_spec("pypdf") and
                         Path("data/raw/Crop Production guide.pdf").exists(),
                         "PDF dependency or production guide unavailable")
    def test_real_sugarcane_guide_has_planting_and_harvest_steps(self):
        from app.crop_guide import _guide_source_pages
        from app.structured_crop_guide import extract_sections
        pages, start, end = _guide_source_pages("Sugarcane")
        sections, method = extract_sections(pages, start, end, "How to grow sugarcane")
        with patch("app.hindi_translation._setting", return_value=""):
            result = render_guide("गन्ना", sections, method)
        for text in ("गन्ने की खेती", "75000", "12 कलियाँ", "कटाई", "12.5"):
            self.assertIn(text, result["answer"])


if __name__ == "__main__":
    unittest.main()
