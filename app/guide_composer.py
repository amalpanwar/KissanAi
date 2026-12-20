"""Compose Hindi guidance from recognizable instructions in a crop guide.

The patterns describe operations and preserve the quantities and conditions
in the source. Unrecognized prose is left for the translation providers.
"""
from __future__ import annotations

import re


_MONTHS = {
    'january': 'जनवरी', 'february': 'फरवरी', 'march': 'मार्च', 'april': 'अप्रैल',
    'may': 'मई', 'june': 'जून', 'july': 'जुलाई', 'august': 'अगस्त',
    'september': 'सितंबर', 'october': 'अक्टूबर', 'november': 'नवंबर', 'december': 'दिसंबर',
}
_ORDINALS = {'first': 'पहले', 'second': 'दूसरे', 'third': 'तीसरे', 'fourth': 'चौथे',
             '1': 'पहले', '2': 'दूसरे', '3': 'तीसरे', '4': 'चौथे'}
_STAGES = {
    'crown root initiation': 'क्राउन रूट बनने की अवस्था',
    'active tillering': 'सक्रिय कल्ले बनने की अवस्था',
    'flowering': 'फूल आने की अवस्था', 'grain filling': 'दाना भरने की अवस्था',
    'panicle initiation': 'बाली बनने की शुरुआत', 'tillering': 'कल्ले बनने की अवस्था',
    'germination': 'अंकुरण', 'pod formation': 'फलियाँ बनने की अवस्था',
    'pod development': 'फलियों के विकास की अवस्था', 'maturity': 'पकने की अवस्था',
}
_NUM = r'\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?'
_DISTRICTS = {
    'theni': 'थेनी', 'dindigul': 'डिंडीगुल', 'karur': 'करूर',
    'coimbatore': 'कोयंबटूर', 'erode': 'इरोड', 'salem': 'सलेम',
    'dharmapuri': 'धर्मपुरी', 'vellore': 'वेल्लोर',
    'tiruvannamalai': 'तिरुवन्नामलाई', 'thiruvannamalai': 'तिरुवन्नामलाई',
    'kancheepuram': 'कांचीपुरम',
}


def _clean(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip().rstrip('.').strip()


def _time_hi(value: str) -> str | None:
    value = _clean(value).lower().replace('sept', 'september') if re.search(r'\bsept\b', value, re.I) else _clean(value).lower()
    value = re.sub(r'\b(\d+)(?:st|nd|rd|th)\b', r'\1', value)
    value = re.sub(r'\b(first|second|third|fourth|[1-4])\s+(week|fortnight)\s+of\s+('
                   + '|'.join(_MONTHS) + r')\b',
                   lambda m: (_MONTHS[m[3]] + ' के ' + _ORDINALS[m[1]]
                              + (' सप्ताह' if m[2] == 'week' else ' पखवाड़े')), value)
    value = re.sub(r'\b(' + '|'.join(_MONTHS) + r')\b', lambda m: _MONTHS[m.group()], value)
    value = re.sub(r'\s+(?:to|[-–])\s+', ' से ', value)
    # Accept only dates or date ranges, never partially translated prose.
    if re.search(r'[a-z]', value) or not any(month in value for month in _MONTHS.values()):
        return None
    return value


def compose_sentence(text: str) -> str | None:
    """Return a complete Hindi instruction only for a recognized source form."""
    s = _clean(text)
    s = re.sub(r'\bThir\s+uvannamalai\b', 'Thiruvannamalai', s, flags=re.I)
    s = re.sub(r'\bco\s+ld\b', 'cold', s, flags=re.I)
    s = re.sub(r'\bn\s+eeds\b', 'needs', s, flags=re.I)
    s = re.sub(r'\bpre[- ]+emergence\b', 'pre-emergence', s, flags=re.I)
    m = re.fullmatch(r'Plains & adjoining areas near to hills and hills in (.+) Districts', s, re.I)
    if m:
        names = [name.strip() for name in re.split(r',\s*|\s+and\s+', m[1], flags=re.I)]
        if all(name.lower() in _DISTRICTS for name in names):
            return (', '.join(_DISTRICTS[name.lower()] for name in names)
                    + ' के मैदानी, पहाड़ियों से लगे और पहाड़ी क्षेत्र उपयुक्त हैं।')
    if re.fullmatch(r'Tropical and Sub tropical cool and dry climate', s, re.I):
        return 'उष्णकटिबंधीय और उपोष्णकटिबंधीय क्षेत्रों में ठंडी और शुष्क जलवायु उपयुक्त है।'
    if re.fullmatch(r'Grown during rabi season and has wide adaptability', s, re.I):
        return 'यह रबी मौसम में उगाई जाती है और कई परिस्थितियों में अनुकूलित हो सकती है।'
    if re.fullmatch(r'Long day plant', s, re.I):
        return 'यह लंबे दिन की फसल है।'
    if re.fullmatch(r'[A-Za-z]+ needs cold and dry climate', s, re.I):
        return 'इस फसल को ठंडी और शुष्क जलवायु की जरूरत होती है।'
    if re.fullmatch(r'[A-Za-z]+ can tolerate severe cold and snow and resume growth '
                    r'with the setting in warm weather in spring', s, re.I):
        return 'यह कड़ी ठंड और बर्फ सह सकती है और वसंत में गर्मी शुरू होने पर फिर बढ़ने लगती है।'
    m = re.fullmatch(r'Ideal sowing time is (.+)', s, re.I)
    if m and (date := _time_hi(m[1])):
        return f'बुवाई का उपयुक्त समय {date}{" तक" if " से " in date else ""} है।'
    m = re.fullmatch(r'Sowing must be completed within (?:the )?(.+)', s, re.I)
    if m and (date := _time_hi(m[1])):
        return f'बुवाई {date} के भीतर पूरी करें।'
    m = re.fullmatch(r'(?:The crop requires|The crop needs) (' + _NUM + r') irrigations? '
                     r'depending on (?:the )?soil type and rainfall', s, re.I)
    if m:
        return f'मिट्टी और वर्षा के अनुसार {m[1]} सिंचाइयाँ करें।'
    m = re.fullmatch(r'(?:\w+|The) crop requires (?:a )?minimum of (\d+) irrigations '
                     r'at the following critical stages', s, re.I)
    if m:
        return f'गाइड में कम से कम {m[1]} सिंचाइयाँ इन महत्वपूर्ण अवस्थाओं पर बताई गई हैं।'
    m = re.fullmatch(r'(.+?) and (.+?) are the most critical stages', s, re.I)
    if m:
        first, second = (_STAGES.get(part.strip().lower().removesuffix(' stage')) for part in m.groups())
        if first and second:
            return f'{first} और {second} सबसे महत्वपूर्ण हैं।'
    m = re.fullmatch(r'Draw (?:the )?lines (' + _NUM + r')\s*(cm|m) apart and sow '
                     r'(?:the )?seeds continuously after application of fertilizers to a depth of (' + _NUM + r')\s*(cm|m)', s, re.I)
    if m:
        return f'उर्वरक देने के बाद {m[1]} {m[2]} की दूरी पर कतारें बनाकर बीज लगातार {m[3]} {m[4]} की गहराई पर बोएँ।'
    m = re.fullmatch(r'(?:Dibble|Sow) (?:the )?seeds? (?:at|to) (?:a )?depth of (' + _NUM + r')\s*(cm|m) '
                     r'(?:adopting|with) (?:a )?spacing of (' + _NUM + r')\s*[x×]\s*(' + _NUM + r')\s*(cm|m)', s, re.I)
    if m:
        return f'बीज {m[1]} {m[2]} गहराई पर बोएँ। कतार और पौधे की दूरी {m[3]} × {m[4]} {m[5]} रखें।'
    m = re.fullmatch(r'Form beds (?:size on|of size|of sizes) (' + _NUM + r')\s*m(?:2|²) '
                     r'or (' + _NUM + r')\s*m(?:2|²)', s, re.I)
    if m:
        return f'{m[1]} या {m[2]} वर्ग मीटर की क्यारियाँ बनाएँ।'
    if re.fullmatch(r'(?:The )?irrigation channels are to be provided sufficiently', s, re.I):
        return 'सिंचाई के लिए पर्याप्त नालियाँ बनाएँ।'
    if re.fullmatch(r'Avoid deep sowing', s, re.I):
        return 'बीज बहुत गहराई में न बोएँ।'
    if re.fullmatch(r'Prepare the land to (?:a )?fine tilth', s, re.I):
        return 'खेत की मिट्टी को भुरभुरा तैयार करें।'
    if re.fullmatch(r'Sow the sprouted seeds uniformly on the seedbed having thin film of water in the surface', s, re.I):
        return 'क्यारी की सतह पर पानी की पतली परत रखते हुए अंकुरित बीज समान रूप से बोएँ।'
    if re.fullmatch(r'Irrigate the crop depending upon the need during different phases of the crop', s, re.I):
        return 'फसल की अलग-अलग अवस्थाओं में जरूरत के अनुसार सिंचाई करें।'
    m = re.fullmatch(r'Apply (half|one third|one fourth|the full dose) of (N|P|K) and (?:the )?full dose of '
                     r'(P\s*2\s*O\s*5) and (K\s*2\s*O) basally before sowing '
                     r'and incorporate (?:(?:them|it) )?in the sowing line', s, re.I)
    if m:
        fraction = {'half': 'आधी', 'one third': 'एक तिहाई', 'one fourth': 'एक चौथाई', 'the full dose': 'पूरी'}[m[1].lower()]
        return f'{m[2]} की {fraction} मात्रा और {m[3]} व {m[4]} की पूरी मात्रा बुवाई से पहले कतार में मिट्टी के साथ मिलाएँ।'
    m = re.fullmatch(r'If (?:a )?herbicide is not applied, (?:give|do) (two|three|\d+) hand weedings '
                     r'on (' + _NUM + r') and (' + _NUM + r') days after sowing', s, re.I)
    if m:
        count = {'two': 'दो', 'three': 'तीन'}.get(m[1].lower(), m[1])
        return f'खरपतवारनाशी न लगाने पर बुवाई के {m[2]} और {m[3]} दिन बाद {count} बार हाथ से निराई करें।'
    m = re.fullmatch(r'Spray (?:PE )?([A-Za-z][A-Za-z -]*?) (' + _NUM + r')\s*(g/ha|kg/ha|ml/ha) '
                     r'as pre[- ]?emergence spray on (' + _NUM + r') days after sowing '
                     r'followed by (one|two|\d+) hand weeding(?:s)? on (' + _NUM + r') days after sowing', s, re.I)
    if m:
        count = {'one': 'एक', 'two': 'दो'}.get(m[5].lower(), m[5])
        return (f'{m[1]} {m[2]} {m[3]} की दर से बुवाई के {m[4]} दिन बाद अंकुरण-पूर्व छिड़काव करें। '
                f'{m[6]} दिन बाद {count} बार हाथ से निराई करें।')
    m = re.fullmatch(r'Harvest (?:the )?(?:crop|grains?) when (?:the )?grains? become hard '
                     r'and (?:the )?straw becomes dry and brittle', s, re.I)
    if m:
        return 'दाने सख्त हो जाएँ और पुआल सूखकर भुरभुरा हो जाए, तब कटाई करें।'
    if re.fullmatch(r'Thresh and winnow (?:the )?grains', s, re.I):
        return 'कटाई के बाद दानों की मड़ाई और सफाई करें।'
    if re.fullmatch(r'Use mechanical threshers to reduce the cost of threshing and winnowing', s, re.I):
        return 'मड़ाई और सफाई की लागत घटाने के लिए यांत्रिक थ्रेशर का उपयोग किया जा सकता है।'
    if re.fullmatch(r'Water stagnation should be avoided at (?:the )?time of germination', s, re.I):
        return 'अंकुरण के समय खेत में पानी जमा न होने दें।'
    if re.fullmatch(r'Leaves will turn yellow and present a dried appearance', s, re.I):
        return 'पकने पर पत्तियाँ पीली होकर सूखी दिखने लगती हैं।'
    if re.fullmatch(r'Grains will be hardened', s, re.I):
        return 'पके दाने सख्त हो जाते हैं।'
    return None


def compose_varieties(text: str) -> str | None:
    """Keep a short list of variety names intact, only in a variety section."""
    s = _clean(text)
    if re.fullmatch(r'[A-Za-z0-9() /.-]+(?:,\s*[A-Za-z0-9() /.-]+)*', s) and re.search(r'\d', s):
        if not re.search(r'\b(?:apply|soil|sow|seed|crop|days|kg|ha|and|or)\b', s, re.I):
            return f'गाइड में दी गई किस्में — {s}।'
    return None


def compose_seed_rate(text: str) -> str | None:
    """Format a standalone seed rate without interpreting surrounding prose."""
    m = re.fullmatch(r'(' + _NUM + r')\s*(kg|g|t)/ha', _clean(text), re.I)
    if m:
        unit = {'kg': 'किग्रा', 'g': 'ग्राम', 't': 'टन'}[m[2].lower()]
        return f'बीज की मात्रा {m[1]} {unit}/हेक्टेयर रखें।'
    m = re.fullmatch(r'(' + _NUM + r') two-budded setts/ha', _clean(text), re.I)
    if m:
        return f'प्रति हेक्टेयर दो कलियों वाले {m[1]} सेट लगाएँ।'
    m = re.fullmatch(r'(' + _NUM + r') kg for long duration (' + _NUM
                     + r') kg for medium duration (' + _NUM
                     + r') kg for short duration varieties and (' + _NUM + r') kg for hybrids', _clean(text), re.I)
    if m:
        return (f'बीज की मात्रा लंबी अवधि की किस्मों के लिए {m[1]} किग्रा, मध्यम अवधि के लिए {m[2]} किग्रा, '
                f'कम अवधि के लिए {m[3]} किग्रा और संकर किस्मों के लिए {m[4]} किग्रा है।')
    return None


def water_schedule(text: str) -> tuple[list[str], str]:
    """Extract explicitly numbered irrigation stages, retaining their time basis."""
    names = '|'.join(re.escape(x) for x in sorted(_STAGES, key=len, reverse=True))
    pattern = re.compile(
        r'\b(?:I|II|III|IV|V|VI|VII)\s*=\s*('
        r'Immediately after (?:sowing|transplanting)|(?:' + names + r')(?: stage)?\s*:\s*'
        + _NUM + r'\s*days after (?:sowing|transplanting))', re.I)
    matches = list(pattern.finditer(text))
    if len(matches) < 2:
        return [], text
    points = []
    for match in matches:
        value = match[1]
        if value.lower().startswith('immediately'):
            action = 'बुवाई' if 'sowing' in value.lower() else 'रोपाई'
            points.append(f'{action} के तुरंत बाद सिंचाई करें।')
        else:
            stage, timing = value.split(':', 1)
            m = re.fullmatch(r'\s*(' + _NUM + r')\s*days after (sowing|transplanting)', timing, re.I)
            label = _STAGES.get(stage.strip().lower().removesuffix(' stage'))
            if not m or not label:
                continue
            basis = 'बुवाई' if m[2].lower() == 'sowing' else 'रोपाई'
            points.append(f'{label} — {basis} के {m[1]} दिन बाद सिंचाई करें।')
    inserted = False
    def remove_stage(match):
        nonlocal inserted
        if not inserted:
            inserted = True
            return '\n@@WATER_STAGES@@\n'
        return ' '
    remainder = pattern.sub(remove_stage, text).strip()
    return points, remainder
