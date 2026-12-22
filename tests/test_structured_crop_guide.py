import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

from app import structured_crop_guide as guide


class StructuredCropGuideTests(unittest.TestCase):
    def test_heading_pages_and_cultivation_order_for_different_crops(self):
        pages = [
            "CLIMATE REQUIREMENT\nA cool climate is suitable.\nCROP MANAGEMENT\n"
            "1. FIELD PREPARATION\nPlough twice with an iron plough and two to three times "
            "with cultivator and prepare the land to a fine tilth.",
            "2. APPLICATION OF FYM OR COMPOST\nSpread 12.5 t/ha of FYM or compost on the "
            "unploughed field and incorporate in the soil.\n"
            "3. SEED TREATMENT WITH FUNGICIDES\nTreat the seeds with Carbendazim or Thiram "
            "at 2 g/kg of seeds 24 hours before sowing.\n"
            "4. SOWING\nDraw lines 20 cm apart.\n"
            "5. WATER MANAGEMENT\nApply water at flowering.\n"
            "6. HARVESTING\nHarvest when the grains become hard.",
        ]
        sections, _ = guide.extract_sections(pages, 0, 1, "how to grow wheat")
        self.assertEqual([s.topic for s in sections],
                         ["climate", "soil", "nutrition", "seed", "planting", "water", "harvest"])
        self.assertEqual(sections[1].first_page, 1)
        self.assertEqual(sections[2].first_page, 2)
        with patch("app.hindi_translation._setting", return_value=""):
            result = guide.render_guide("गेहूं", sections)
        self.assertRegex(result["answer"], r"### \d+\. खेत की तैयारी")
        self.assertIn("### खाद, उर्वरक और रसायन", result["answer"])
        self.assertIn("12.5 टन/हेक्टेयर", result["answer"])
        self.assertIn("Carbendazim या Thiram", result["answer"])
        self.assertIn("PDF पृष्ठ 2", result["answer"])
        self.assertEqual(result["guide_evidence"][1]["text"], sections[1].text)
        self.assertEqual(result["translation"]["status"], "partial")

    def test_methods_are_not_mixed(self):
        pages = [
            "CROP MANAGEMENT\n1. TRANSPLANTED PUDDLED LOWLAND RICE\n"
            "1.1. FIELD PREPARATION\nPrepare the transplanted field.\n"
            "2. DRY SEEDED RAINFED UN-PUDDLED LOWLAND RICE WITH\n"
            "SUPPLEMENTAL IRRIGATION\n2.1. FIELD PREPARATION\nPrepare the dry field.\n"
            "2.2. SOWING\nSow dry seed at 20 cm spacing."
        ]
        sections, method = guide.extract_sections(pages, 0, 0, "semi-dry rice")
        self.assertIn("SUPPLEMENTAL", method)
        self.assertTrue(any("dry field" in s.text for s in sections))
        self.assertFalse(any("transplanted field" in s.text for s in sections))

    def test_ocr_tables_do_not_become_variety_instructions(self):
        pages = ["1. VARIETY: COW(W)1, TNAU Samba Wheat COW 2. "
                 "2. Morphological Description of COW(W)1 Particulars "
                 "Duration 85-90 110 Grain yield 2364 4040."]
        sections, _ = guide.extract_sections(pages, 0, 0)
        self.assertEqual(len(sections), 1)
        self.assertIn("COW 2", sections[0].text)
        self.assertNotIn("Grain yield", sections[0].text)

    def test_protected_values_and_names_survive_azure_html(self):
        text = "Apply 37.5 kg ZnSO4 and Thiram at 2 g/kg."
        masked, values = guide._masked_html(text)
        self.assertIn('class="notranslate"', masked)
        translated = guide._restore_html("लगाएं " + "".join(
            f'<span class="notranslate" id="k{i}">changed</span>' for i in range(len(values))), values)
        for value in values:
            self.assertIn(value, translated)
        with self.assertRaises(ValueError):
            guide._restore_html("लगाएं", values)

    def test_azure_batches_then_falls_back_per_fragment(self):
        settings = {"AZURE_TRANSLATOR_KEY": "test", "SARVAM_API_KEY": "test"}
        with patch("app.hindi_translation._setting", side_effect=lambda key, default="": settings.get(key, default)), \
             patch.object(guide.azure_cutoff, "before_cutoff", return_value=True), \
             patch.object(guide, "_azure_batch", return_value=["पहला वाक्य।", None]), \
             patch.object(guide, "_sarvam_one", return_value="दूसरा वाक्य।") as sarvam:
            translated, info = guide.translate_fragments(["First sentence.", "Second sentence."])
        self.assertEqual(translated, ["पहला वाक्य।", "दूसरा वाक्य।"])
        self.assertEqual(info["providers_used"], ["azure", "sarvam"])
        sarvam.assert_called_once()

    def test_doses_are_extracted_and_abbreviations_expanded(self):
        with patch("app.hindi_translation._setting", return_value=""):
            translated, _ = guide.translate_fragments([
                "Apply 21.7 kg ZnSO4, 32 kg S basally for soils having Zn and S deficiencies.",
                "Apply remaining half of N at crown root initiation stage (15-20 DAS).",
            ])
        self.assertIn("21.7 किग्रा जिंक सल्फेट", translated[0])
        self.assertIn("32 किग्रा गंधक", translated[0])
        self.assertIn("15-20 दिन बाद", translated[1])
        self.assertNotIn("DAS", translated[1])

    def test_protected_manure_and_variety_names(self):
        _, values = guide._masked_html("Apply enriched farmyard manure with TNAU Samba Wheat COW 2.")
        self.assertIn("समृद्ध गोबर की सड़ी खाद", values)
        self.assertIn("TNAU Samba Wheat COW 2", values)
        self.assertEqual(guide._expand_abbreviations("35th DAS"), "35 days after sowing")

    def test_translation_disabled_does_not_call_providers(self):
        settings = {"KISAANAI_HINDI_TRANSLATION": "0", "AZURE_TRANSLATOR_KEY": "test"}
        with patch("app.hindi_translation._setting", side_effect=lambda key, default="": settings.get(key, default)), \
             patch.object(guide, "_azure_batch") as azure:
            translated, info = guide.translate_fragments(["Sow the seeds."])
        self.assertEqual(translated, [None])
        self.assertIn("translation_disabled", info["failure_reasons"])
        azure.assert_not_called()

    def test_mixed_agent_answer_preserves_guide_evidence(self):
        from app.agent_system import AgentResult, Coordinator, ToolAgent
        evidence = [{"text": "Sow the seeds.", "first_page": 12, "last_page": 12}]
        agents = {
            "agronomy": ToolAgent(lambda g, p: AgentResult("बुवाई करें।", metadata={
                "guide_evidence": evidence, "translation": {"status": "translated"}})),
            "weather": ToolAgent(lambda g, p: AgentResult("मौसम साफ है।")),
        }
        coordinator = Coordinator(agents)
        with patch.object(coordinator, "plan", return_value=(["agronomy", "weather"], "rules")):
            result = coordinator.answer("How to grow wheat and what is the weather?")
        self.assertEqual(result["guide_evidence"], evidence)
        self.assertIn("बुवाई करें", result["answer"])
        self.assertIn("मौसम साफ है", result["answer"])

    def test_unavailable_translation_is_visible_and_not_marked_translated(self):
        section = guide.Section("water", "WATER MANAGEMENT", "Water is needed at a special stage.", 12, 12)
        with patch("app.hindi_translation._setting", return_value=""):
            result = guide.render_guide("मक्का", [section])
        self.assertIn("English source chunks", result["answer"])
        self.assertNotIn(section.text, result["answer"])
        self.assertEqual(result["translation"]["status"], "fallback")
        self.assertTrue(result["guide_evidence"][0]["translation_failed"])

    def test_bulleted_inputs_and_decimal_values(self):
        sections, _ = guide.extract_sections([
            "III. MANAGEMENT OF FIELD OPERATIONS\n• Seed rate (kg/ha) : 110-120 (Pure crop)\n"
            "• Fertilizers (kg/ha) : 25 N 50 P2O5\n• Spacing : 45 x 30 cm"
        ], 0, 0)
        self.assertEqual([s.topic for s in sections], ["seed_rate", "nutrition", "planting"])
        self.assertIn("110-120", sections[0].text)

    def test_alternate_fallow_system_is_only_selected_when_requested(self):
        pages = ["CROP MANAGEMENT\n1. SOWING\nSow the main crop.\n"
                 "2. HARVESTING\nHarvest the pods.\nSOYABEAN IN RICE FALLOWS\n"
                 "1. SOWING\nSow in rice fallows."]
        regular, _ = guide.extract_sections(pages, 0, 0, "grow soybean")
        fallow, method = guide.extract_sections(pages, 0, 0, "soybean in rice fallows")
        self.assertTrue(any("main crop" in s.text for s in regular))
        self.assertFalse(any("Sow in rice fallows" in s.text for s in regular))
        self.assertIn("RICE FALLOWS", method)
        self.assertTrue(any("Sow in rice fallows" in s.text for s in fallow))

    @unittest.skipUnless(importlib.util.find_spec("pypdf") and
                         Path("data/raw/Crop Production guide.pdf").exists(),
                         "PDF extraction dependency or production guide unavailable")
    def test_real_guide_covers_multiple_crops_and_pages(self):
        from app.crop_guide import _guide_source_pages, _resolve_crop_name
        crops = {
            "गेहूं की खेती कैसे करें": ("Wheat", {"soil", "planting", "nutrition", "water", "harvest"}),
            "बाजरे की खेती कैसे करें": ("Cumbu", {"soil", "planting", "nutrition", "water", "harvest"}),
            "Bajra ki kheti kaise kare": ("Cumbu", {"soil", "planting", "nutrition", "water", "harvest"}),
            "How to grow sugarcane": ("Sugarcane", {"soil", "planting", "nutrition", "water", "harvest"}),
            "धान की खेती कैसे करें": ("Rice", {"soil", "planting", "nutrition", "water", "harvest"}),
            "How to grow maize": ("Maize", {"soil", "planting", "nutrition", "water", "harvest"}),
            "How to grow black gram": ("Blackgram", {"soil", "planting", "nutrition", "water", "harvest"}),
        }
        for question, (crop, expected) in crops.items():
            with self.subTest(crop=crop):
                self.assertEqual(_resolve_crop_name(question), crop)
                pages, start, end = _guide_source_pages(crop)
                sections, _ = guide.extract_sections(pages, start, end, question)
                self.assertTrue(expected.issubset({s.topic for s in sections}))
                self.assertTrue(all(start + 1 <= s.first_page <= s.last_page <= end + 1
                                    for s in sections))

    @unittest.skipUnless(importlib.util.find_spec("pypdf") and
                         Path("data/raw/Crop Production guide.pdf").exists(),
                         "PDF extraction dependency or production guide unavailable")
    def test_irrigated_and_rainfed_groundnut_are_separate(self):
        from app.crop_guide import _guide_source_pages
        pages, start, end = _guide_source_pages("Groundnut")
        rain, rain_method = guide.extract_sections(pages, start, end, "rainfed groundnut")
        irrigated, irrigated_method = guide.extract_sections(pages, start, end, "irrigated groundnut")
        self.assertIn("Rainfed", rain_method)
        self.assertIn("Irrigated", irrigated_method)
        self.assertNotEqual({s.first_page for s in rain}, {s.first_page for s in irrigated})

    @unittest.skipUnless(importlib.util.find_spec("pypdf") and
                         Path("data/raw/Crop Production guide.pdf").exists(),
                         "PDF extraction dependency or production guide unavailable")
    def test_small_millet_packages_do_not_mix_species(self):
        from app.crop_guide import _guide_source_pages, _resolve_crop_name
        pages, start, end = _guide_source_pages("Small Millets")
        for question, name in [("foxtail millet", "TENAI"), ("little millet", "SAMAI"),
                               ("kodo millet", "VARAGU")]:
            with self.subTest(question=question):
                self.assertEqual(_resolve_crop_name(question), "Small Millets")
                sections, method = guide.extract_sections(pages, start, end, question)
                self.assertIn(name, method)
                self.assertTrue(any(s.topic == "soil" for s in sections))
                self.assertTrue(any(s.topic == "nutrition" for s in sections))
        sections, _ = guide.extract_sections(pages, start, end, "proso millet")
        self.assertFalse(sections)

    @unittest.skipUnless(importlib.util.find_spec("pypdf") and
                         Path("data/raw/Crop Production guide.pdf").exists(),
                         "PDF extraction dependency or production guide unavailable")
    def test_advisor_routes_bajra_and_other_crops_without_a_model(self):
        from app.advisor import AdvisorConfig, RAGAdvisor
        advisor = RAGAdvisor(AdvisorConfig("unused", "unused", "/tmp/no-index.npz", "/tmp/no-metadata.csv", 3))
        with patch("app.hindi_translation._setting", return_value=""), \
             patch.object(advisor, "_ensure_agri_intent_semantic_index", side_effect=AssertionError("no model")):
            for question in ["Bajra ki kheti kaise kare", "बाजरे की खेती कैसे करें", "How to grow sugarcane", "How to grow rice",
                             "How to grow sesame", "How to grow soybean"]:
                with self.subTest(question=question):
                    result = advisor.answer(question)
                    self.assertEqual(result["topic"], "crop_guide")
                    self.assertTrue(result["guide_evidence"])
                    self.assertIn("PDF पृष्ठ", result["answer"])


if __name__ == "__main__":
    unittest.main()
