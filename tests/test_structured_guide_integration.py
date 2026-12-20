import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class StructuredGuideIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("pypdf") and
                         Path("data/raw/Crop Production guide.pdf").exists(),
                         "PDF dependency or guide unavailable")
    def test_overview_reaches_agent_with_citations_and_translation_status(self):
        from app.advisor import RAGAdvisor
        from app.agent_tools import AdvisorTools
        from app.hindi_translation import translate_answer

        advisor = RAGAdvisor.__new__(RAGAdvisor)
        with patch("app.hindi_translation._setting", return_value=""):
            result = advisor._answer_crop_guide_from_sources("How to grow wheat")
        self.assertEqual(result["topic"], "crop_guide")
        self.assertIn("### 1.", result["answer"])
        self.assertIn("80:40:40", result["answer"])
        self.assertTrue(result["english_source_chunks"])
        self.assertEqual(result["translation"]["version"], "structured-guide-v2")
        tools = AdvisorTools(SimpleNamespace(_answer_legacy=lambda _: result))
        agent = tools.agronomy("guide", {"question": "How to grow wheat", "context": ""})
        self.assertEqual(agent.metadata["translation"], result["translation"])
        self.assertEqual(agent.metadata["english_source_chunks"], result["english_source_chunks"])
        self.assertEqual(translate_answer(result), result)


if __name__ == "__main__":
    unittest.main()
