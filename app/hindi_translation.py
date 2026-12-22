"""English-to-Hindi translation with Azure Translator, Sarvam, and local IndicTrans2 fallbacks."""
from __future__ import annotations

from functools import lru_cache
import json
import os
import re
import sys
from urllib.request import Request, urlopen
from app import azure_cutoff
MODEL = 'ai4bharat/indictrans2-en-indic-dist-200M'
TRANSLATION_VERSION = 'indictrans2-200m-v1'


class TranslationValidationError(ValueError):
    pass

# Preserve structured links, code, quantities, units and formulae as indivisible tokens.
FORMULA = r'\b(?:ZnSO\s*4|MnSO\s*4|FeSO\s*4|P\s*[2₂]\s*O\s*[5₅]|K\s*[2₂]\s*O|NPK|NAA|FYM|SSP|DAP|DAS|IST|UTC|GMT|PIB|NSKE|H\.R\.Brix|EC|SC|GR|CG|WP|WG|SL|SP|Zn|S|N|P|K)\b'
UNIT = r'(?:kg|g|mg|ml|mL|L|litres?|liters?|tonnes?|tons?|t|cm|mm|m|ha|acres?|hectares?|ppm|%(?:SC|EC|GR|CG|WP|WG|SL|SP)?|°C|quintals?)(?:\s*/\s*(?:kg|g|mg|ml|mL|L|litres?|liters?|ha|hectare|acre))?'
NUMBER = r'\d+(?:[.,:/–-]\d+)*'
SCIENTIFIC_NUMBER = r'\b\d+(?:\.\d+)?\s*[x×]\s*10(?:\s*\^\s*\d+|\d+)\b'
TECHNICAL_NAME = r'(?i:\b(?:Atrazine|Oxyfluorfen|Oxyflurofen|Glyphosate|Sodium\s+metasilicate|Gluconacetobacter\s+diazotrophicus|Lindane|Chlorantraniliprole|Fipronil|Quinalphos|Phosalone|Carbofuran|Sturmiopsis\s+inferens|Chilo\s+infuscatellus|Trichogramma\s+chilonis|Scirpophaga\s+excerptalis|Isotima\s+javensis|TNAU\s+Biofert-I|Biofert-I)\b)'
PROTECTED = re.compile(
    r'\[PDF page \d+\]|```[\s\S]*?```|`[^`\n]+`|\[[^\]\n]*\]\([^)]+\)|https?://[^\s<>\)]+|\*\*|__|\||'
    + SCIENTIFIC_NUMBER + r'|'
    + NUMBER + r'(?:\s*' + UNIT + r'(?![A-Za-z]))?(?:\s*' + FORMULA + r')?(?:\s*' + UNIT + r'(?![A-Za-z]))?|'
    + FORMULA + r'|' + TECHNICAL_NAME + r'|(?i:\b(?:i|ii|iii|iv|v|vi|vii|viii|ix|x)\.)|(?i:\b(?:TNAU\s+Samba\s+Wheat\s+COW\s*2|TNAU\s+Samba\s+Wheat\s+COW2|Carbendazim|Thiram|Thir\s+am|Carboxin|Phorate|Carbofuran|Endosulfan|Methyl\s+de\s+meton|Dimethoat|Isoproturon|Azospirillum|Phosphobacteria|Azophos|TNAU|PE|COW\s*\(W\)\s*\d+|CO\s*\d+|Samba\s+Wheat|Pennisetum\s+glaucum)\b)'
)
NON_HINDI = re.compile(r'[^\u0900-\u097f\n]+')
TOKEN = re.compile(r'ZXQ[A-Z]+QXZ')


def _setting(name: str, default: str = '') -> str:
    value = os.getenv(name)
    if value is not None and value.strip():
        return value.strip()
    # Streamlit secrets are read only when Streamlit is already in use.
    st = sys.modules.get('streamlit')
    if st is not None:
        try:
            return str(st.secrets.get(name, default)).strip()
        except Exception:
            pass
    return default


def _token(index: int) -> str:
    label = ''
    while True:
        label = chr(65 + index % 26) + label
        index = index // 26 - 1
        if index < 0:
            return 'ZXQ' + label + 'QXZ'


def _protected_names(result: dict) -> list[str]:
    """Use explicit entity metadata, never guess names from capitalized prose."""
    names = list(result.get('protected_names') or [])
    keys = ('place', 'sub_district', 'district', 'state', 'city', 'name', 'person_name')
    def add_location(location):
        if isinstance(location, dict):
            names.extend(location.get(k) for k in keys)
    add_location(result.get('location'))
    for message in (result.get('agent_trace') or {}).get('messages', []):
        payload = message.get('payload', {})
        add_location((payload.get('evidence') or {}).get('location'))
        # Context is supplied by the app's location controls. It is not sent.
        context = payload.get('context', '')
        names.extend(re.findall(
            r'(?:^|\|)\s*(?:State|District|Subdistrict|Place|City|Name|नाम|जिला|स्थान)\s*:\s*([^|]+)',
            context, re.I,
        ))
    # Preserve the complete resolved weather location, including geocoder names
    # absent from the local lookup table and legacy weather responses.
    names.extend(re.findall(
        r'(?:मौसम|पूर्वानुमान|बारिश)[^\n()]*\(([^()\n]+)\)',
        str(result.get('answer', '')),
    ))
    return sorted({n.strip() for n in names if isinstance(n, str) and n.strip()},
                  key=len, reverse=True)


def _protect(text: str, names: list[str] | None = None) -> tuple[str, dict[str, str]]:
    values = {}
    def replace(match):
        token = _token(len(values))
        values[token] = match.group()
        return token
    # Names are matched before numbers/formulae; longest names win. Restore the
    # exact matched spelling after translation, including case and spaces.
    entity_pattern = '|'.join(r'(?<!\w)' + re.escape(n) + r'(?!\w)' for n in (names or []))
    pattern = re.compile(entity_pattern + '|' + PROTECTED.pattern) if entity_pattern else PROTECTED
    return pattern.sub(replace, text), values


def _chunks(text: str, limit: int = 1800) -> list[str]:
    chunks = []
    while len(text) > limit:
        boundary = text.rfind(' ', 0, limit + 1)
        if boundary <= 0:
            raise ValueError('Oversized translation token')
        chunks.append(text[:boundary])
        text = text[boundary + 1:]
    if text:
        chunks.append(text)
    return chunks

def _sentence_chunks(text: str, limit: int = 700) -> list[str]:
    """Keep IndicTrans inputs short enough to isolate a bad sentence or placeholder."""
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9])', text.strip())
    chunks = []
    current = ""
    for sentence in sentences:
        if len(sentence) > limit:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_chunks(sentence, limit))
        elif not current:
            current = sentence
        elif len(current) + len(sentence) + 1 <= limit:
            current = f"{current} {sentence}"
        else:
            chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


def _protected_pattern(names: list[str] | None = None) -> re.Pattern:
    """Keep technical entities and structure out of the MT model input."""
    name_patterns = [r'(?<!\w)' + re.escape(name) + r'(?!\w)'
                     for name in (names or []) if name]
    structural = r'(?m:^[ \t]*(?:#{1,6}[ \t]*|[-+*][ \t]+|\d+[.)][ \t]+))|\n+|:|\[(?:PDF\s+)?page\s+\d+\]|\[\d+\]'
    return re.compile('|'.join(name_patterns + [PROTECTED.pattern, structural]), re.IGNORECASE)
@lru_cache(maxsize=1)
def _load_model(hf_token: str):
    """Load the translation model once per process; inference stays on-host."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    try:
        # Current IndicTransToolkit releases export the processor at package root.
        from IndicTransToolkit import IndicProcessor
    except ImportError:
        # Retain compatibility with older toolkit installations.
        from IndicTransToolkit.processor import IndicProcessor

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, trust_remote_code=True, token=hf_token or None,
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL, trust_remote_code=True, token=hf_token or None,
    ).to(device)
    model.eval()
    return torch, tokenizer, model, IndicProcessor(inference=True), device


@lru_cache(maxsize=256)
def _translate(text: str, hf_token: str = '') -> str:
    torch, tokenizer, model, processor, device = _load_model(hf_token)
    prepared = processor.preprocess_batch(
        [text], src_lang='eng_Latn', tgt_lang='hin_Deva',
    )
    inputs = tokenizer(
        prepared, truncation=True, padding='longest',
        return_tensors='pt', return_attention_mask=True,
    ).to(device)
    with torch.inference_mode():
        generated = model.generate(
            **inputs, use_cache=True, min_length=0, max_length=512,
            num_beams=4, num_return_sequences=1,
        )
    decoded = tokenizer.batch_decode(
        generated, skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )
    outputs = processor.postprocess_batch(decoded, lang='hin_Deva')
    output = outputs[0] if outputs else ''
    if not isinstance(output, str) or not output.strip():
        raise TranslationValidationError('empty_response')
    # Each protected item must occur exactly once and stay in source order.
    if TOKEN.findall(output) != TOKEN.findall(text):
        raise TranslationValidationError('protected_values_changed')
    residual = TOKEN.sub('', output)
    if re.search(r'\d', residual) or re.search(r'[A-Za-z]', residual):
        raise TranslationValidationError('untranslated_text_or_new_numbers')
    if not re.search(r'[\u0900-\u097f]', residual):
        raise TranslationValidationError('hindi_missing')
    return output.strip()


def _validate_translation_output(source: str, output: str) -> str:
    if not isinstance(output, str) or not output.strip():
        raise TranslationValidationError('empty_response')
    if TOKEN.findall(output) != TOKEN.findall(source):
        raise TranslationValidationError('protected_values_changed')
    residual = TOKEN.sub('', output)
    if re.search(r'\d', residual) or re.search(r'[A-Za-z]', residual):
        raise TranslationValidationError('untranslated_text_or_new_numbers')
    if not re.search(r'[\u0900-\u097f]', residual):
        raise TranslationValidationError('hindi_missing')
    return output.strip()


@lru_cache(maxsize=512)
def _translate_sarvam(text: str, api_key: str) -> str:
    """Translate one short prose fragment through Sarvam's hosted text API."""
    if len(text) > 2000:
        raise TranslationValidationError('sarvam_input_too_long')
    payload = {
        "input": text,
        "source_language_code": "en-IN",
        "target_language_code": "hi-IN",
        "model": "sarvam-translate:v1",
        "mode": "formal",
        "numerals_format": "international",
    }
    request = Request(
        "https://api.sarvam.ai/translate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"api-subscription-key": api_key, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=20) as response:
            data = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        code = getattr(exc, "code", None)
        if code:
            raise TranslationValidationError(f"sarvam_http_{code}") from None
        if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower():
            raise TranslationValidationError('sarvam_timeout') from None
        raise TranslationValidationError('sarvam_request_failed') from None
    return _validate_translation_output(text, str(data.get("translated_text", "")))


def _translate_azure(text: str, api_key: str, region: str, endpoint: str = '') -> str:
    if not azure_cutoff.before_cutoff():
        raise TranslationValidationError('azure_cutoff')
    return _translate_azure_cached(text, api_key, region, endpoint)


@lru_cache(maxsize=512)
def _translate_azure_cached(text: str, api_key: str, region: str, endpoint: str = '') -> str:
    """Translate one short prose fragment with Azure Translator Text API."""
    if len(text) > 50000:
        raise TranslationValidationError('azure_input_too_long')
    base = (endpoint or 'https://api.cognitive.microsofttranslator.com').rstrip('/')
    url = base + '/translate?api-version=3.0&from=en&to=hi'
    headers = {
        "Ocp-Apim-Subscription-Key": api_key,
        "Content-Type": "application/json; charset=UTF-8",
    }
    # The region header is required for regional/multi-service resources, but
    # optional for a single-service Global Translator resource.
    if region:
        headers["Ocp-Apim-Subscription-Region"] = region
    request = Request(
        url,
        data=json.dumps([{"text": text}]).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=20) as response:
            data = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        code = getattr(exc, "code", None)
        if code:
            raise TranslationValidationError(f"azure_http_{code}") from None
        if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower():
            raise TranslationValidationError('azure_timeout') from None
        raise TranslationValidationError('azure_request_failed') from None
    try:
        output = data[0]['translations'][0]['text']
    except (IndexError, KeyError, TypeError):
        raise TranslationValidationError('azure_invalid_response') from None
    return _validate_translation_output(text, str(output))


def _failure_reason(exc: Exception, provider: str) -> str:
    if isinstance(exc, TranslationValidationError):
        return str(exc)
    if provider == 'local' and isinstance(exc, ImportError):
        # ImportError.name identifies the missing module without exposing secrets.
        return f"local_import_error:{getattr(exc, 'name', None) or 'unknown_module'}"
    status = getattr(getattr(exc, 'response', None), 'status_code', None)
    if provider == 'local' and status:
        return f"local_model_http_{status}"
    return type(exc).__name__ if provider == 'local' else f"{provider}_{type(exc).__name__}"


def translate_answer(result: dict) -> dict:
    """Translate only unresolved English prose; preserve deterministic Hindi and source details.

    Azure Translator is tried first for each short prose fragment, followed by
    Sarvam and local IndicTrans2. Values, technical names, citations, and
    formatting stay out of all translation requests.
    """
    existing = result.get('translation')
    if isinstance(existing, dict) and existing.get('version') == 'structured-guide-v2':
        return result
    if (isinstance(existing, dict) and existing.get('status') in {
            'translated', 'partial', 'not_needed', 'source_answer_fallback'}):
        return result
    original = str(result.get('answer', ''))
    azure_key = _setting('AZURE_TRANSLATOR_KEY') if azure_cutoff.before_cutoff() else ''
    azure_region = _setting('AZURE_TRANSLATOR_REGION')
    azure_endpoint = _setting('AZURE_TRANSLATOR_ENDPOINT')
    sarvam_key = _setting('SARVAM_API_KEY')
    hf_token = _setting('HF_TOKEN')
    info = {
        'provider': 'hybrid',
        'model': 'Azure Translator -> Sarvam -> ' + MODEL,
        'target_language': 'hi-IN',
        'version': 'azure-sarvam-indictrans2-fallback-v1',
    }

    def finish(answer, status, reason=None, **details):
        metadata = {**info, 'status': status, **details}
        if reason:
            metadata['reason'] = reason
        return {**result, 'answer': answer, 'translation': metadata}

    unavailable = 'इस उत्तर का पूरा हिंदी अनुवाद अभी उपलब्ध नहीं है। कृपया फिर प्रयास करें.'

    def failed_translation(reason, status='fallback', **details):
        if original.strip():
            if result.get('topic') in {'crop_guide', 'crop_guide_followup'}:
                return finish(original, 'source_answer_fallback', reason,
                              answer_language='en-IN', **details)
            return finish(original, status, reason, **details)
        return finish(unavailable, status, reason, **details)

    if _setting('KISAANAI_HINDI_TRANSLATION', '1').lower() in {'0', 'false', 'no'}:
        return failed_translation('disabled', 'disabled')
    if TOKEN.search(original):
        return failed_translation('reserved_token_in_source')
    if not azure_key and not sarvam_key and not hf_token:
        return failed_translation('no_translation_provider_configured', 'not_configured')

    pattern = _protected_pattern(_protected_names(result))
    spans = list(pattern.finditer(original))
    prose = []
    cursor = 0
    for match in spans:
        if match.start() > cursor:
            prose.append((cursor, match.start(), original[cursor:match.start()]))
        cursor = match.end()
    if cursor < len(original):
        prose.append((cursor, len(original), original[cursor:]))
    pending = [(start, end, fragment) for start, end, fragment in prose
               if re.search(r'[A-Za-z]', fragment)]
    if not pending:
        return finish(original, 'not_needed', provider='deterministic',
                      model=None, providers_used=[])

    output_parts = []
    failed_fragments = []
    providers_used = set()
    provider_failures = []
    translated_count = 0
    cursor = 0
    local_import_failed = False
    for start, end, fragment in pending:
        output_parts.append(original[cursor:start])
        run_cursor = 0
        # Hindi deterministic labels can share a text node with English PDF
        # prose. Send only non-Hindi runs to translation.
        for run_match in NON_HINDI.finditer(fragment):
            run = run_match.group()
            if not re.search(r'[A-Za-z]', run):
                continue
            output_parts.append(fragment[run_cursor:run_match.start()])
            leading = run[:len(run) - len(run.lstrip())]
            trailing = run[len(run.rstrip()):]
            core = run[len(leading):len(run) - len(trailing) if trailing else None]
            translated_chunks = []
            for chunk in _sentence_chunks(core):
                if not re.search(r'[A-Za-z]', chunk):
                    translated_chunks.append(chunk)
                    continue
                translated = None
                errors = []
                if azure_key:
                    try:
                        translated = _translate_azure(chunk, azure_key, azure_region, azure_endpoint)
                        providers_used.add('azure')
                    except Exception as exc:
                        reason = _failure_reason(exc, 'azure')
                        errors.append(reason)
                        provider_failures.append({'provider': 'azure', 'reason': reason})
                if translated is None and sarvam_key:
                    try:
                        translated = _translate_sarvam(chunk, sarvam_key)
                        providers_used.add('sarvam')
                    except Exception as exc:
                        reason = _failure_reason(exc, 'sarvam')
                        errors.append(reason)
                        provider_failures.append({'provider': 'sarvam', 'reason': reason})
                if translated is None and hf_token and local_import_failed:
                    errors.append('local_dependencies_unavailable')
                if translated is None and hf_token and not local_import_failed:
                    try:
                        translated = _validate_translation_output(
                            chunk, _translate(chunk, hf_token),
                        )
                        providers_used.add('local')
                    except Exception as exc:
                        reason = _failure_reason(exc, 'local')
                        errors.append(reason)
                        provider_failures.append({'provider': 'local', 'reason': reason})
                        local_import_failed = isinstance(exc, ImportError)
                if translated is None:
                    # Preserve the original answer text; failed_fragments records
                    # the exact sentence and reason for the translation status panel.
                    translated_chunks.append(chunk)
                    failed_fragments.append({
                        'text': chunk,
                        'reason': errors[-1] if errors else 'no_translation_provider_configured',
                    })
                else:
                    translated_chunks.append(translated)
                    translated_count += 1
            output_parts.append(leading + ' '.join(translated_chunks) + trailing)
            run_cursor = run_match.end()
        output_parts.append(fragment[run_cursor:])
        cursor = end
    output_parts.append(original[cursor:])
    output = ''.join(output_parts)
    used = sorted(providers_used)
    provider_label = 'hybrid' if len(used) > 1 else (used[0] if used else 'none')
    model_label = {
        'azure': 'Azure Translator NMT',
        'sarvam': 'sarvam-translate:v1',
        'local': MODEL,
        'hybrid': 'Azure Translator / Sarvam / ' + MODEL,
    }.get(provider_label, info['model'])
    info.update({'provider': provider_label, 'model': model_label})

    if failed_fragments:
        status = 'partial' if translated_count else (
            'source_answer_fallback' if result.get('topic') in {'crop_guide', 'crop_guide_followup'} else 'fallback'
        )
        metadata = {
            **info, 'status': status,
            'reason': failed_fragments[0]['reason'],
            'failure_reason': failed_fragments[0]['reason'],
            'failed_fragments': len(failed_fragments),
            'providers_used': used,
            'provider_failures': provider_failures[:10],
            'untranslated_fragments': [
                {'text': item['text'][:500], 'reason': item['reason']}
                for item in failed_fragments[:10]
            ],
        }
        if status == 'source_answer_fallback':
            metadata['answer_language'] = 'en-IN'
        elif status == 'partial':
            metadata['answer_language'] = 'mixed'
        return {**result, 'answer': output, 'translation': metadata}
    return finish(output, 'translated', translated_fragments=translated_count,
                  providers_used=used, provider_failures=provider_failures[:10])
