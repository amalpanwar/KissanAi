import os
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from app import approved_cache_azure, azure_cutoff, hindi_translation, structured_crop_guide


class AzureCutoffTests(unittest.TestCase):
    def test_exact_ist_boundary(self):
        boundary = datetime(2027, 1, 2, 18, 30, tzinfo=timezone.utc)
        self.assertTrue(azure_cutoff.before_cutoff(boundary - timedelta(microseconds=1)))
        self.assertFalse(azure_cutoff.before_cutoff(boundary))
        self.assertFalse(azure_cutoff.before_cutoff(boundary + timedelta(days=1)))

    def test_cache_disabled_even_if_secrets_remain(self):
        with patch.object(azure_cutoff, "before_cutoff", return_value=False), \
             patch.dict(os.environ, {
                 "KISAANAI_AZURE_APPROVED_CACHE": "1",
                 "KISAANAI_AZURE_CACHE_BACKEND": "blob",
                 "AZURE_APPROVED_CACHE_CONNECTION_STRING": "unused",
             }), patch.object(approved_cache_azure, "_client") as client:
            self.assertIsNone(approved_cache_azure.configuration())
            self.assertIsNone(approved_cache_azure.get("a" * 64))
            self.assertFalse(approved_cache_azure.put({"cache_key": "a" * 64}))
            client.assert_not_called()

    def test_direct_translator_calls_cannot_start_network_after_cutoff(self):
        with patch.object(azure_cutoff, "before_cutoff", return_value=False), \
             patch.object(hindi_translation, "urlopen") as single, \
             patch.object(structured_crop_guide, "urlopen") as batch:
            with self.assertRaisesRegex(hindi_translation.TranslationValidationError, "azure_cutoff"):
                hindi_translation._translate_azure("Text", "unused", "")
            with self.assertRaisesRegex(ValueError, "azure_cutoff"):
                structured_crop_guide._azure_batch(["Text"], "unused", "")
            single.assert_not_called()
            batch.assert_not_called()

    def test_translation_skips_azure_and_uses_fallback(self):
        settings = {"AZURE_TRANSLATOR_KEY": "unused", "SARVAM_API_KEY": "test",
                    "KISAANAI_HINDI_TRANSLATION": "1"}
        with patch.object(azure_cutoff, "before_cutoff", return_value=False), \
             patch.object(hindi_translation, "_setting", side_effect=lambda k, default="": settings.get(k, default)), \
             patch.object(hindi_translation, "_translate_azure") as azure, \
             patch.object(hindi_translation, "_translate_sarvam", return_value="खेत तैयार करें।"):
            result = hindi_translation.translate_answer({"answer": "Prepare the field."})
            azure.assert_not_called()
            self.assertIn("खेत तैयार करें।", result["answer"])
        with patch.object(azure_cutoff, "before_cutoff", return_value=False), \
             patch.object(hindi_translation, "_setting", side_effect=lambda k, default="": settings.get(k, default)), \
             patch.object(structured_crop_guide, "_azure_batch") as azure, \
             patch.object(structured_crop_guide, "_offline_sentence", return_value=None), \
             patch("app.guide_composer.compose_sentence", return_value=None), \
             patch("app.guide_operations.compose_operation", return_value=None), \
             patch.object(structured_crop_guide, "_sarvam_one", return_value="खेत तैयार करें।"):
            result, info = structured_crop_guide.translate_fragments(["Prepare the field."])
            azure.assert_not_called()
            self.assertEqual(result, ["खेत तैयार करें।"])
            self.assertNotIn("azure", info["providers_used"])


if __name__ == "__main__":
    unittest.main()
