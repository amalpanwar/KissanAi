# Structured crop guides

Cultivation questions use the same heading-based extraction and layout for
every crop chapter in `data/raw/Crop Production guide.pdf`. The response groups
soil, seed, planting, nutrition, irrigation and harvest instructions by phase.
Fertilizer and chemical instructions appear in a separate table. Each entry
cites its physical PDF page, and the English passages are available in the
response footer.

When the guide separates cultivation systems, the app selects the requested
system where it can identify one. Otherwise it uses the first identifiable
system and labels that choice. Regional recommendations still need local
verification. The app omits uninterpretable tables rather than guessing their
row values.

The chat displays numbered cultivation phases and short Hindi bullet points.
Irrigation schedules are split into individual stages, and input instructions
are grouped in a cited table. Verbatim English is available in the source
expander. Recognizable instructions are composed from the guide's values,
then remaining sentences are sent to Azure Translator. Set
`AZURE_TRANSLATOR_KEY` and, for regional resources,
`AZURE_TRANSLATOR_REGION` in Streamlit secrets or environment variables.
`AZURE_TRANSLATOR_API_KEY` is also accepted. Remaining fragments can fall back
to `SARVAM_API_KEY` and then local IndicTrans2 with `HF_TOKEN` and its Python
dependencies. Set `KISAANAI_HINDI_TRANSLATION=0` to disable translation.
If a fragment cannot be translated, it is omitted from the Hindi steps and
the answer points to the English source expander. The translation status
reports partial coverage. No missing recommendation is inferred.

To check the parser and translation behavior, run
`python -m unittest discover -s tests -p 'test_structured_crop_guide.py' -v`.
The PDF integration tests require `pypdf` and the guide file. Provider responses
are mocked in tests, so verify live credentials in the deployed app separately.
