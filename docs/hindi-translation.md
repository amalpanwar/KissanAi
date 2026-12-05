# Hindi translation provider setup

English answer fragments are translated in this order: Azure Translator F0,
Sarvam, then the local AI4Bharat `ai4bharat/indictrans2-en-indic-dist-200M`
checkpoint. Deterministic Hindi crop-guide answers remain untouched. Azure
Translator is used only for prose fragments; numeric values, units, formulas,
links, markup, and explicit entity names are protected and restored.

## Model access and deployment

To enable the recommended Azure F0 provider, create a single-service Global
Translator resource and add its key as a top-level Streamlit secret. For a
regional or multi-service resource, also set its region. Do not commit keys.
If Azure fails, Sarvam is tried next. The local IndicTrans2 model
is the final fallback and requires its Hugging Face access conditions accepted
and a read token in `HF_TOKEN`. Its PyTorch/Transformers dependencies and model
weights must fit the app host's memory and disk; the 200M checkpoint is smaller
than the 1B checkpoint, but still needs runtime resources.

Example Streamlit secret:

```toml
AZURE_TRANSLATOR_KEY = "your-azure-translator-key"
# Leave blank for a single-service Global Translator resource.
AZURE_TRANSLATOR_REGION = ""
# Optional: only set if using a custom endpoint.
AZURE_TRANSLATOR_ENDPOINT = ""
HF_TOKEN = "your-hugging-face-read-token"
KISAANAI_HINDI_TRANSLATION = "1"
```

## Translation behavior

- The answer is split into short prose fragments; numeric values, units,
  formulas, links, markup, and explicit entity names are masked and restored.
- Azure Translator is tried first per fragment, followed by Sarvam and local
  IndicTrans2 if configured. Provider failures are recorded without exposing keys.
- The app validates that masks are preserved and that output contains Hindi.
  If all providers fail for a fragment, it is marked untranslated in diagnostics;
  source evidence and page references are unchanged.
- Successful text chunks are cached in process memory. This cache clears on app
  restart. Complete deterministic Hindi crop-guide responses skip translation.
- Set `KISAANAI_HINDI_TRANSLATION=0` to disable translation.

The checkpoint is MIT-licensed. Translation quality and deployment memory use
should be evaluated with representative agronomy answers before relying on it.
See the [official model card](https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M)
and [IndicTrans2 documentation](https://github.com/AI4Bharat/IndicTrans2).
