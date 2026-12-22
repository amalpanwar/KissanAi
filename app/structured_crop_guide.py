"""Build page-cited, crop-specific overviews from the guide's own headings.

The heading vocabulary describes operations, not crop recommendations. All
recommendations, dates and quantities come from the selected PDF section.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import html
from html.parser import HTMLParser
import json
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from app import azure_cutoff


@dataclass(frozen=True)
class Section:
    topic: str
    heading: str
    text: str
    first_page: int
    last_page: int


# Longest headings are matched first. These are section names, never advice.
TOPICS = {
    'climate': ('CLIMATE REQUIREMENT OF COTTON', 'CLIMATE REQUIREMENT', 'CLIMATE REQUIRMENT', 'CLIMATE RQUIREMENT',
                'CLIMATIC REQUIREMENT', 'CLIMATE'),
    'season': ('DISTRICT/SEASON VARIETIES', 'SEASON AND VARIETIES', 'SEASON AND VARIETY',
               'SEASONS AND VARIETIES', 'TIME OF SOWING', 'SOWING SEASON', 'SEASONS', 'SEASON'),
    'area': ('SUITABLE DISTRICTS', 'AREA'),
    'variety': ('SELECTION OF SEEDS', 'VARIETIES', 'VARIETY'),
    'soil': ('CROP FIELD PREPARATION', 'PREPARATION OF THE FIELD', 'PREPARATION OF FIELD',
             'PREPARATION OF LAND', 'FIELD PREPARATION', 'FIELD PREPERATION',
             'LAND PREPARATION', 'LAND PREPERATION', 'FARM LAND PREPARATION',
             'FARM LAND PREPERATION', 'PREPARATORY CULTIVATION', 'SOIL PREPARATION',
             'LAND PREPARATION', 'SOIL REQUIREMENT', 'LAND REQUIREMENT', 'SOIL'),
    'nursery': ('NURSERY PREPARATION', 'PREPARATION OF NURSERY', 'LAYING THE NURSERY',
                'NURSERY PRACTICES', 'NURSERY MANAGEMENT', 'FORMING RAISED BED',
                'FORMING SEEDBEDS', 'WET NURSERY', 'DRY NURSERY'),
    'seed': ('SEED TREATMENT WITH THE FUNGICIDES AND BIOFERTILIZERS',
             'SEED TREATMENT WITH BACTERIAL CULTURE', 'SEED TREATMENT WITH BIOFERTILIZER',
             'SEED TREATMENT WITH FUNGICIDES', 'PRE-TREATMENT OF SEEDS WITH BIOFERTILIZER',
             'PRE-TREATMENT OF SEEDS', 'SEED TREATMENT', 'SETT TREATMENT',
             'PREPARATION OF SETTS FOR PLANTING', 'TREATMENT OF SEED', 'PRE-TREATMENT OF SEED',
             'PRE TREATMENT OF SEEDS', 'PRE-SOWING SEED TREATMENT'),
    'seed_rate': ('SEED RATE AND SOWING', 'SEED RATE', 'QUALITY OF SEEDS', 'SELECTION OF GOOD QUALITY SEEDS'),
    'planting': ('TRANSPLANTING SEEDLINGS OR SOWING PRE-TREATED SEEDS',
                 'FORMING BEDS AND CHANNEL', 'FORMING BEDS', 'FORMATION OF RIDGES AND FURROWS',
                 'FORMING RIDGES AND FURROWS OR BEDS',
                 'FORMING RIDGES AND FURROWS/BEDS', 'FORMING RIDGES AND FURROWS',
                 'SOWING AND COVERING THE SEEDS', 'STAND ESTABLISHMENT', 'SEEDS AND SOWING',
                 'TRANSPLANTING', 'SOWING OF SEEDS',
                 'SOWING', 'PLANTING', 'SPACING'),
    'nutrition': ('STAGES OF APPLICATION OF FERTILIZERS', 'MANURES AND FERTILIZERS', 'MANURES AND FERTILIZER APPLICATION',
                  'TOP DRESSING OF FERTILISER',
                  'APPLICATION OF ORGANIC MANURES', 'APPLICATION OF INORGANIC FERTILIZERS',
                  'FERTILIZER REQUIREMENT', 'FERTILIZERS', 'FOLIAR APPLICATION', 'APPLICATION OF FERTILIZERS',
                  'APPLICATION OF FERTILIZER', 'FERTILIZER APPLICATION', 'FERTILIZER APPLICATIONS',
                  'BASAL APPLICATION OF ORGANIC MANURES', 'BASAL APPLICATION OF FERTILIZER',
                  'BASAL APPLICATION OF PERTILIZER', 'APPLICATION OF INORGANIC FERTILIZERS',
                  'APPLICATION OF FYM OR COMPOST',
                  'APPLICATION OF FYM TO THE NURSERY', 'APPLICATION OF FYM',
                  'APPLICATION OF MICRONUTRIENT MIXTURE', 'APPLICATION OF MICRONUTRIENTS',
                  'APPLICATION OF MICRONUTRIENT', 'TOP DRESSING WITH FERTILIZERS',
                  'TOP DRESSING WITH NITROGEN', 'TOP DRESSING OF FERTILIZERS', 'TOP DRESSING', 'NUTRIENT MANAGEMENT',
                  'BIOFERTILIZER FOR SUGARCANE', 'FERTIGATION', 'FERTILIZER', 'MANURING'),
    'water': ('SUPPLEMENTAL IRRIGATION', 'WATER MANAGEMENT', 'WATER REQUIREMENT', 'IRRIGATION SCHEDULE', 'IRRIGATION TO THE SEED BED',
              'IRRIGATION'),
    'weeds': ('HOEING, HAND-WEEDING AND EARTHING UP', 'HOEING AND WEEDING', 'WEEDING',
              'WEED MANAGEMENT IN PURE CROP OF SUGARCANE', 'WEED MANAGEMENT', 'WEED CONTROL', 'EARTHING UP'),
    'care': ('THINNING AND GAP FILLING', 'THINNING OUT SEEDLINGS', 'GAP FILLING', 'PRUNING TECHNIQUE',
             'THINNING OF THE SEEDLINGS AND GAP FILLING',
             'FILLING UP GAPS', 'THINNING', 'TRASH MULCHING', 'DETRASHING', 'PROPPING',
             'AFTER CULTIVATION', 'CROPPING SYSTEMS', 'RAISING INTER CROPS'),
    'protection': ('PEST AND DISEASE MANAGEMENT', 'DISEASE MANAGEMENT IN NURSERY',
                   'PROTECTION OF SEEDLINGS IN THE NURSERY FROM PEST ATTACK',
                   'INSECT MANAGEMENT', 'DISEASE MANAGEMENT', 'CROP PROTECTION', 'PLANT PROTECTION'),
    'harvest': ('THRESHING, CLEANING, DRYING AND STORING', 'POST HARVEST OPERATIONS', 'JUDGE WHEN TO HARVEST',
                'SYMPTOMS OF MATURITY', 'PRE-HARVEST PRACTICES', 'HARVESTING AND PROCESSING', 'HARVESTING THE CROP',
                'HARVESTING', 'THRESHING', 'HARVEST'),
}

LABELS = {
    'climate': 'जलवायु', 'season': 'मौसम और बुवाई का समय', 'area': 'उपयुक्त क्षेत्र',
    'variety': 'किस्म और बीज चयन', 'soil': 'मिट्टी और खेत की तैयारी', 'nursery': 'नर्सरी की तैयारी',
    'seed': 'बीज और रोपण सामग्री का उपचार', 'seed_rate': 'बीज की मात्रा',
    'planting': 'बुवाई और रोपण', 'nutrition': 'उर्वरक और पोषक तत्व', 'water': 'सिंचाई प्रबंधन',
    'weeds': 'खरपतवार प्रबंधन', 'care': 'फसल की देखभाल', 'protection': 'रोग और कीट प्रबंधन',
    'harvest': 'कटाई और बाद की तैयारी',
}
PHASE = {
    'climate': 0, 'season': 0, 'area': 0, 'variety': 0, 'soil': 1, 'nursery': 2,
    'seed': 2, 'seed_rate': 2, 'planting': 3, 'nutrition': 4, 'water': 5,
    'weeds': 6, 'care': 6, 'protection': 6, 'harvest': 7,
}
PHASE_LABELS = ('जलवायु, मिट्टी और किस्म', 'खेत की तैयारी', 'बीज और नर्सरी',
                'बुवाई या रोपण', 'खाद और उर्वरक प्रबंधन', 'सिंचाई',
                'फसल की देखभाल', 'कटाई और बाद की तैयारी')

_PACKAGE_NAMES = {
    'tenai': ('tenai', 'foxtail', 'कंगनी'),
    'samai': ('samai', 'little millet', 'कुटकी'),
    'varagu': ('varagu', 'kodo', 'कोदो'),
    'panivaragu': ('panivaragu', 'proso'),
    'kudiraivali': ('kudiraivali', 'kuthiraivali', 'barnyard'),
}

_TITLE_TO_TOPIC = {name: topic for topic, names in TOPICS.items() for name in names}
_titles = '|'.join(re.escape(name).replace(r'\ ', r'\s+') for name in
                   sorted(_TITLE_TO_TOPIC, key=len, reverse=True))
_NUMBER = r'(?:\d+(?:\.\d+)*|[IVX]+)\.'
_HEADING_NUMBER = r'(?:\d+(?:\.\d+)*\.|[IVX]+\.|\d+\.\d+(?:\.\d+)*|\d{1,2}[ \t]{2,})'
_HEADING = re.compile(r'(?<!\S)(?:(?P<num>' + _HEADING_NUMBER + r')\s*)?(?P<title>' + _titles + r')(?![A-Za-z])', re.I)
_BULLET_HEADING = re.compile(r'(?m)^[ \t]*[•\x00*–-][ \t]*(?P<title>' + _titles + r')(?![A-Za-z])', re.I)
_BOUNDARY = re.compile(r'(?<!\S)' + _NUMBER + r'\s+(?=[A-Z][A-Z /(),-]{4,}(?:\s|$))')
_METHOD = re.compile(
    r'(?m)^[ \t]*(?:\d+|[IVX]+)\.[ \t]+(?P<title>(?:TRANSPLANTED PUDDLED|WET SEEDED|'
    r'DRY SEEDED|RAIN FED|RAINFED|RATOON|IRRIGATED|SEMI[- ]DRY|AEROBIC)[A-Z /()-]*)'
    r'(?:\n(?P<continuation>SUPPLEMENTAL IRRIGATION))?[ \t]*$|'
    r'^[ \t]*(?:\d+|[IVX]+)\.[ \t]+(?P<simple>Rainfed|Irrigated|Ratoon)[ \t]*$|'
    r'^[ \t]*(?P<standalone>(?:RAINFED|IRRIGATED|RATOON) (?:COTTON|MAIZE|SORGHUM)|'
    r'[A-Z][A-Z -]+ IN (?:RICE|WHEAT) FALLOWS)[ \t]*$')
_START = re.compile(r'(?m)^[ \t]*(?:CROP[ \t]+MANAGEMENT(?:\b|(?=SYSTEMS))|'
                    r'MANAGEMENT OF FIELD OPERATIONS)')
_STOP = re.compile(r'(?im)^[ \t]*(?:(?:\d+|[IVX]+)\.[ \t]*)?(?:CROP PHYSIOLOGY|POST[- ]?HARVEST TECHNOLOGY|'
                   r'MANAGEMENT OF THE FIELD AFTER HARVEST|.{0,45}(?:VARIETAL|HYBRID) SEED PRODUCTION)\b')


def _space(text: str) -> str:
    text = re.sub(r'\s+', ' ', text.replace('\x00', ' ')).strip(' •\n\t:')
    # Repair known OCR splits without joining unrelated words.
    for wrong, right in ((r'\bThir\s+am\b', 'Thiram'), (r'\bs\s+eeds\b', 'seeds'),
                         (r'\bth\s+e\b', 'the'), (r'\bD\s+ecember\b', 'December'),
                         (r'\bblanke\s+t\b', 'blanket'), (r'\bbetwee\s+n\b', 'between'),
                         (r'\btreatm\s+ent\b', 'treatment'), (r'\bseas\s+on\b', 'season'),
                         (r'\bn\s+eed\b', 'need'), (r'\bshal\s+low\b', 'shallow'),
                         (r'\bSprinkle\s+r\b', 'Sprinkler'), (r'\bgrandgrowth\b', 'grand growth'),
                         (r'\bdependi\s+ng\b', 'depending'), (r'\bintiation\b', 'initiation'),
                         (r'\bwi\s+th\b', 'with'), (r'\binterv\s+als\b', 'intervals'),
                         (r'\bd eep\b', 'deep'), (r'\bse edlings\b', 'seedlings'),
                         (r'\bunde\s+r\b', 'under'), (r'\bwe\s+tlands\b', 'wetlands'),
                         (r'\bspac\s+ing\b', 'spacing'), (r'\bpositi\s+on\b', 'position'),
                         (r'\bf\s+or\b', 'for'),
                         (r'\brecomme\s+ndations\b', 'recommendations'),
                         (r'\bk\s+g\b', 'kg'), (r'\bmechan\s+ical\b', 'mechanical')):
        text = re.sub(wrong, right, text, flags=re.I)
    return text


def _method_preference(question: str) -> str:
    q = question.lower()
    if re.search(r'rice fallow|धान के बाद|धान की परती', q):
        return 'fallow'
    if re.search(r'semi[- ]?dry|supplemental|अर्ध.?शुष्क', q):
        return 'semi'
    if re.search(r'rain\s*fed|वर्षा आधारित|बारानी', q):
        return 'rain'
    if re.search(r'\birrigated\b|(?<!अ)सिंचित', q):
        return 'irrigated'
    if re.search(r'direct[- ]?seed|dry[- ]?seed|सीधी बुवाई', q):
        return 'dry'
    if re.search(r'wet[- ]?seed', q):
        return 'wet'
    if re.search(r'transplant|रोपाई', q):
        return 'transplant'
    if re.search(r'ratoon|पेड़ी', q):
        return 'ratoon'
    return ''


def _method_matches(title: str, preference: str) -> bool:
    title = title.lower()
    return {
        'semi': 'supplemental' in title or 'semi' in title,
        'rain': ('rainfed' in title or 'rain fed' in title) and 'supplemental' not in title,
        'dry': 'dry seeded' in title and 'supplemental' not in title,
        'wet': 'wet seeded' in title,
        'transplant': 'transplanted' in title,
        'ratoon': 'ratoon' in title,
        'irrigated': 'irrigated' in title,
        'fallow': 'fallow' in title,
    }.get(preference, False)


def extract_sections(pages: list[str], start: int, end: int, question: str = '') -> tuple[list[Section], str]:
    """Extract within zero-based inclusive crop pages, retaining physical PDF pages."""
    offsets, pieces, size = [], [], 0
    for i in range(max(0, start), min(len(pages), end + 1)):
        page = str(pages[i] or '')
        lines = page.splitlines()
        if lines:
            # Some PDF pages have the printed folio and the first heading on
            # the same extracted line. The guide changes offset mid-document.
            folios = {str(i + 1 - delta) for delta in (0, 10, 11, 12)}
            first = lines[0].lstrip()
            number = re.match(r'^(\d{1,4})(?:[ \t]+|$)', first)
            if number and number.group(1) in folios:
                lines[0] = first[number.end():]
                if not lines[0].strip():
                    lines.pop(0)
            if lines:
                lines[0] = re.sub(r'^\d{1,2}(?=CROP MANAGEMENT)', '', lines[0])
        if lines and lines[-1].strip() in {str(i + 1), str(i + 1 - 12)}:
            lines.pop()
        page = '\n'.join(lines) + '\n'
        offsets.append((size, i + 1))
        pieces.append(page)
        size += len(page)
    if not pieces:
        return [], ''
    text = ''.join(pieces)
    starts = [item[0] for item in offsets]

    def page_at(pos):
        return offsets[max(0, bisect_right(starts, pos) - 1)][1]

    # Specialty chapters can use named cultivation systems instead of numbered
    # field-operation headings. Keep each system in its own source range.
    specialty = list(re.finditer(r'(?im)^[ \t]*CULTIVATION OF [A-Z][A-Z ]+ MUSHROOM[ \t]*$', text))
    if specialty and not _START.search(text):
        requested = re.search(r'oyster|milky|ऑयस्टर|दूधिया|ढींगरी', question, re.I)
        term = {'दूधिया': 'milky', 'ऑयस्टर': 'oyster', 'ढींगरी': 'oyster'}.get(
            requested.group().lower(), requested.group().lower()) if requested else ''
        selected = next((m for m in specialty if term and term in m.group().lower()), specialty[0])
        right = next((m.start() for m in specialty if m.start() > selected.start()), len(text))
        cost = re.search(r'(?im)^[ \t]*ECONOMICS\b', text[selected.end():right])
        if cost:
            right = selected.end() + cost.start()
        body = re.sub(r'\s+', ' ', text[selected.end():right]).replace('•', '\n')
        sections = []
        for sentence in _sentences(body):
            topic = ('harvest' if re.search(r'\bharvest|cropping cycle', sentence, re.I)
                     else 'climate' if re.search(r'temperature|relative humidity', sentence, re.I)
                     else 'water' if re.search(r'water spray|sprayed with water', sentence, re.I)
                     else 'planting')
            sections.append(Section(topic, 'CULTIVATION', sentence,
                                    page_at(selected.start()), page_at(max(selected.start(), right - 1))))
        return sections, _space(selected.group())

    management = _START.search(text)
    split = management.start() if management else 0
    stop = _STOP.search(text, split)
    if not management and stop and stop.start() < 250 and 'SEED PRODUCTION' in stop.group().upper():
        # Some crops have only a seed-production chapter in this guide.
        stop = _STOP.search(text, stop.end())
    limit = stop.start() if stop else len(text)
    methods = list(_METHOD.finditer(text, split, limit))
    preference = _method_preference(question)
    def method_title(match):
        return _space(' '.join(filter(None, (match.group('title'), match.group('continuation'),
                                              match.group('simple'), match.group('standalone')))))

    chosen = next((m for m in methods if _method_matches(method_title(m), preference)), None)
    if (chosen is None and methods and methods[0].start() - split < 4000 and not preference
            and not 'FALLOW' in method_title(methods[0]).upper()):
        chosen = methods[0]
    method_name = method_title(chosen) if chosen else ''
    # Improvement/season headings can precede management. Do not mix alternate
    # management systems into a single set of recommendations.
    ranges = [(0, split)] if split else []
    if chosen:
        next_method = next((m.start() for m in methods if m.start() > chosen.start()), limit)
        if 'TRANSPLANTED PUDDLED' in method_name:
            # Later numbered sections describe different establishment systems.
            alternate = re.search(r'(?im)^[ \t]*\d+\.(?:6|7|8)\.[ \t]*'
                                  r'(?:Seedling throwing|Transplanted hybrid|INTEGRATED CROP MANAGEMENT)',
                                  text[chosen.end():next_method])
            if alternate:
                next_method = chosen.end() + alternate.start()
        ranges.append((chosen.end(), next_method))
    else:
        ranges.append((split, methods[0].start() if methods else limit))
        irrigated = re.search(r'\bPREPARATION OF (?:THE )?FIELD FOR IRRIGATED (?:COTTON|MAIZE)\b',
                               text[split:methods[0].start() if methods else limit])
        if irrigated:
            method_name = 'IRRIGATED ' + irrigated.group().split()[-1]
    packages = list(re.finditer(r'(?im)^[ \t]*Package of practices for (?P<name>[A-Z]+)', text))
    if packages:
        q = question.lower()
        requested = next((name for name, aliases in _PACKAGE_NAMES.items()
                          if any(alias in q for alias in aliases)), '')
        package = next((m for m in packages if m.group('name').lower() == requested), None)
        if requested and not package:
            return [], ''  # Do not substitute another millet's rates.
        package = package or packages[0]
        right = next((m.start() for m in packages if m.start() > package.start()), limit)
        ranges = [(package.end(), right)]
        method_name = 'PACKAGE OF PRACTICES FOR ' + package.group('name').upper()
    result = []
    for left, right in ranges:
        chunk = text[left:right]
        marks = []
        for match in _HEADING.finditer(chunk):
            title = match.group('title')
            line_start = not chunk[chunk.rfind('\n', 0, match.start()) + 1:match.start()].strip()
            line_end = re.match(r'[ \t]*(?:\n|:|$)', chunk[match.end():])
            heading_spacing = re.match(r'[ \t]{2,}\S', chunk[match.end():])
            inline_heading = (re.search(r'[.!?][ \t]+$', chunk[max(0, match.start() - 5):match.start()])
                              and line_end)
            if not match.group('num') and ((not line_start and not inline_heading) or not title[0].isupper()
                                           or not (title.isupper() or line_end or heading_spacing)):
                continue
            canonical = _space(title).upper()
            topic = _TITLE_TO_TOPIC.get(canonical)
            if topic:
                marks.append((match.start(), match.end(), topic, canonical))
        for match in _BULLET_HEADING.finditer(chunk):
            title = _space(match.group('title')).upper()
            if not any(a <= match.start('title') < b for a, b, _, _ in marks):
                marks.append((match.start(), match.end(), _TITLE_TO_TOPIC[title], title))
        # Unrecognized numbered headings also end the previous section.
        occupied = [(a, b) for a, b, _, _ in marks]
        for match in _BOUNDARY.finditer(chunk):
            if not any(a <= match.start() < b for a, b in occupied):
                marks.append((match.start(), match.end(), None, ''))
        for match in re.finditer(r'(?m)^[ \t]*[A-Z][A-Z /(),-]{5,}[ \t]*$', chunk):
            if not any(a <= match.start() < b or match.start() <= a < match.end() for a, b in occupied):
                marks.append((match.start(), match.end(), None, ''))
        marks.sort()
        for index, (a, b, topic, title) in enumerate(marks):
            if topic is None or (left == 0 and split and topic not in
                                 {'climate', 'season', 'area', 'variety', 'seed_rate', 'seed'}):
                continue
            end_pos = marks[index + 1][0] if index + 1 < len(marks) else len(chunk)
            raw = chunk[b:end_pos]
            raw_start = b
            if topic == 'soil' and re.search(r'\b(?:F\s*N|S\s*N)\s*=', raw, re.I):
                # STCR tables are calculations for a particular soil and yield
                # target, not general soil-selection instructions.
                continue
            if topic == 'water' and re.search(r'\bMonths\b.*?\bcondition', raw, re.I | re.S):
                prose = re.search(r'(?im)^[ \t]*For drip irrigation,', raw)
                if prose:
                    raw_start += prose.start()
                    raw = raw[prose.start():]
            if topic == 'water':
                table = re.search(r'\bDays of irrigation interval\b', raw, re.I)
                if table:
                    # Keep the preceding irrigation guidance. The extracted
                    # table below has no reliable column associations.
                    raw = raw[:table.start()]
            # Soil-test equations and morphology tables need a separate soil
            # test or layout-aware interpretation. Keep the prose before them.
            cuts = list(re.finditer(r'\b(?:Soil test crop response|STCR[- ]?IPNS|Morphological Description|'
                                    r'Morphological Characters|Particulars|Initial soil test values)\b', raw, re.I))
            if cuts:
                cut = next((m for m in cuts if m.start() > 120 or
                            re.match(r'Morphological|Particulars|Initial soil', m.group(), re.I)), None)
                if cut:
                    raw = re.sub(r'\s+\d+\.\s*$', '', raw[:cut.start()])
                elif re.match(r'\s*(?:[ivx]+\.|Soil test crop response)', raw, re.I):
                    instruction = re.search(r'\b(?:If soil test|Apply|Adopt)\b', raw, re.I)
                    if instruction:
                        raw_start += instruction.start()
                        raw = raw[instruction.start():]
            body = _space(raw)
            body = re.sub(r'^[\s:•]+', '', body)
            if not body or re.match(r'^(?:See (?:the )?Crop Protection Chapter|[-–]+)$', body, re.I):
                continue
            # Tables without reliable row boundaries are not recommendations.
            if len(body) > 2500 and (len(re.findall(r'\b\d+(?:\.\d+)?\b', body)) > 35):
                continue
            if len(body) > 2600:
                sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', body)
                body = ' '.join(sentences[:8])[:2600].rsplit(' ', 1)[0]
            section = Section(topic, title, body, page_at(left + a),
                              page_at(left + max(b, raw_start + len(raw) - 1)))
            result.extend(_split_mixed_section(section))
    # Preserve distinct operations, while removing exact repeated PDF text.
    seen, unique = set(), []
    for section in result:
        key = (section.topic, section.text.casefold())
        if key not in seen:
            unique.append(section)
            seen.add(key)
    return unique, method_name


def _split_mixed_section(section: Section) -> list[Section]:
    """A PDF's sowing/after-cultivation heading can contain several operations."""
    if section.topic not in {'seed_rate', 'planting', 'care'}:
        return [section]
    cues = {
        'seed': r'Seed hardening|On the day of sowing',
        'planting': r'Drill sow|The seeds can also be sown|Depth of sowing|Pre-monsoon sowing',
        'care': r'Thinning and gap filling|Gap filling|Thinning should',
    }
    if section.heading == 'AFTER CULTIVATION' and re.search(r'Azospirillum|Azophos|Phosphobacteria', section.text[:200], re.I):
        cues['nutrition'] = r'(?!)'
    combined = '|'.join(f'(?P<{topic}>{pattern})' for topic, pattern in cues.items())
    matches = list(re.finditer(r'(?<=[.!?])\s+(?=' + combined + r')', section.text, re.I))
    parts, start, topic, heading = [], 0, section.topic, section.heading
    if section.heading == 'AFTER CULTIVATION' and 'nutrition' in cues:
        topic, heading = 'nutrition', 'APPLICATION OF BIOFERTILIZERS'
    for match in matches:
        parts.append(Section(topic, heading, section.text[start:match.start()].strip(),
                             section.first_page, section.last_page))
        start = match.end()
        following = section.text[start:]
        for new_topic, pattern in cues.items():
            if re.match(pattern, following, re.I):
                topic, heading = new_topic, new_topic.upper()
                break
    parts.append(Section(topic, heading, section.text[start:].strip(), section.first_page, section.last_page))
    return [part for part in parts if part.text]


# Protect values and names in the translation request. The surrounding sentence
# stays intact so the translator can put words in natural Hindi order.
_PROTECTED = re.compile(
    r'\b(?:\d+(?:[.,:/–-]\d+)*(?:\s*(?:kg|g|t|mg|ml|L|cm|mm|ha|ppm|°C)'
    r'(?:\s*/\s*(?:kg|ha|L))?(?![A-Za-z]))?|'
    r'enriched farmyard manure|farmyard manure|TNAU\s+Samba\s+Wheat\s+COW\s*\d+|'
    r'NPK|NAA|N|P|K|Zn|S|ZnSO\s*4|FeSO\s*4|MnSO\s*4|P\s*2\s*O\s*5|K\s*2\s*O|'
    r'Carbendazim|Thiram|Carboxin|Captan|Isoproturon|Imidacloprid|Azospirillum|'
    r'Pendimethalin|Glyphosate|Mancozeb|Fipronil|Cypermethrin|Chlorpyrifos|'
    r'Carbofuran|Phorate|Endosulfan|Dimethoate|Tebuconazole|Propiconazole|'
    r'Azoxystrobin|Atrazine|Metribuzin|Fluchloralin|Triazophos|'
    r'Azophos|Phosphobacteria|Pseudomonas fluorescens|Trichoderma viride|'
    r'KCl|Gypsum|Urea|DAP|SSP|PSB|'
    r'(?-i:[A-Z]{2,}(?:\s*\([A-Z]+\))?\s*\d+[A-Z]?)|'
    r'Co\s*\d{3,}|[A-Za-z][A-Za-z-]+(?=\s*@)|'
    r'[A-Za-z]+(?:conazole|strob(in|yn)|thrin|uron|chlor|mycin))\b',
    re.I,
)

_TERM_HI = {
    'farmyard manure': 'गोबर की सड़ी खाद',
    'enriched farmyard manure': 'समृद्ध गोबर की सड़ी खाद',
}


def _expand_abbreviations(text: str) -> str:
    text = re.sub(r'\b(\d+)(?:st|nd|rd|th)\b', r'\1', text, flags=re.I)
    for pattern, replacement in (
        (r'\bDAS\b', 'days after sowing'),
        (r'\bDAT\b', 'days after transplanting'),
        (r'\bEFYM\b', 'enriched farmyard manure'),
        (r'\bFYM\b', 'farmyard manure'),
    ):
        text = re.sub(pattern, replacement, text, flags=re.I)
    return text


class _Restorer(HTMLParser):
    def __init__(self, values):
        super().__init__(convert_charrefs=True)
        self.values, self.parts, self.plain, self.seen, self.inside = values, [], [], [], False

    def handle_starttag(self, tag, attrs):
        if tag == 'span':
            ident = dict(attrs).get('id', '')
            if not re.fullmatch(r'k\d+', ident):
                raise ValueError('invalid_protected_span')
            index = int(ident[1:])
            if index >= len(self.values) or self.inside:
                raise ValueError('invalid_protected_span')
            self.parts.append(self.values[index])
            self.seen.append(index)
            self.inside = True

    def handle_endtag(self, tag):
        if tag == 'span':
            self.inside = False

    def handle_data(self, data):
        if not self.inside:
            self.parts.append(data)
            self.plain.append(data)


def _masked_html(text):
    values, parts, last = [], [], 0
    for match in _PROTECTED.finditer(text):
        parts.append(html.escape(text[last:match.start()]))
        index = len(values)
        values.append(_TERM_HI.get(match.group().lower(), match.group()))
        parts.append(f'<span class="notranslate" id="k{index}">{html.escape(match.group())}</span>')
        last = match.end()
    parts.append(html.escape(text[last:]))
    return ''.join(parts), values


def _restore_html(translated, values):
    parser = _Restorer(values)
    parser.feed(translated)
    parser.close()
    if parser.inside or sorted(parser.seen) != list(range(len(values))):
        raise ValueError('protected_values_changed')
    result = ''.join(parser.parts).strip()
    plain = ''.join(parser.plain)
    if not re.search(r'[\u0900-\u097f]', plain):
        raise ValueError('hindi_missing')
    if re.search(r'\b[A-Za-z]{3,}(?:\s+[A-Za-z]{3,}){2,}\b', plain):
        raise ValueError('untranslated_prose')
    return result


def _azure_batch(texts, key, region):
    if not azure_cutoff.before_cutoff():
        raise ValueError('azure_cutoff')
    payload = [_masked_html(t) for t in texts]
    query = urlencode({'api-version': '3.0', 'from': 'en', 'to': 'hi', 'textType': 'html'})
    headers = {'Content-Type': 'application/json', 'Ocp-Apim-Subscription-Key': key}
    if region:
        headers['Ocp-Apim-Subscription-Region'] = region
    request = Request('https://api.cognitive.microsofttranslator.com/translate?' + query,
                      data=json.dumps([{'Text': body} for body, _ in payload]).encode(),
                      headers=headers, method='POST')
    with urlopen(request, timeout=12) as response:
        rows = json.loads(response.read().decode())
    if not isinstance(rows, list) or len(rows) != len(payload):
        raise ValueError('invalid_batch')
    results = []
    for row, (_, values) in zip(rows, payload):
        try:
            results.append(_restore_html(row['translations'][0]['text'], values))
        except (KeyError, IndexError, TypeError, ValueError):
            results.append(None)
    return results


def _masked_text(text):
    from app.hindi_translation import _token
    values = []
    def mask(match):
        values.append(_TERM_HI.get(match.group().lower(), match.group()))
        return _token(len(values) - 1)
    return _PROTECTED.sub(mask, text), values


def _restore_text(output, values):
    from app.hindi_translation import _token
    from collections import Counter
    from app.hindi_translation import TOKEN
    if not isinstance(output, str) or Counter(TOKEN.findall(output)) != Counter(_token(i) for i in range(len(values))):
        raise ValueError('protected_values_changed')
    for i, value in enumerate(values):
        output = output.replace(_token(i), value)
    if not re.search(r'[\u0900-\u097f]', output):
        raise ValueError('hindi_missing')
    if re.search(r'\b[A-Za-z]{3,}(?:\s+[A-Za-z]{3,}){2,}\b', output):
        raise ValueError('untranslated_prose')
    return output.strip()


def _sarvam_one(text, key):
    masked, values = _masked_text(text)
    request = Request('https://api.sarvam.ai/translate', data=json.dumps({
        'input': masked, 'source_language_code': 'en-IN', 'target_language_code': 'hi-IN',
        'model': 'sarvam-translate:v1', 'numerals_format': 'international',
    }).encode(), headers={'Content-Type': 'application/json', 'api-subscription-key': key}, method='POST')
    with urlopen(request, timeout=6) as response:
        output = json.loads(response.read().decode()).get('translated_text')
    return _restore_text(output, values)


def _indic_one(text, token):
    from app.hindi_translation import _load_model
    masked, values = _masked_text(text)
    torch, tokenizer, model, processor, device = _load_model(token)
    prepared = processor.preprocess_batch([masked], src_lang='eng_Latn', tgt_lang='hin_Deva')
    inputs = tokenizer(prepared, truncation=True, padding='longest', return_tensors='pt',
                       return_attention_mask=True).to(device)
    with torch.inference_mode():
        generated = model.generate(**inputs, max_length=512, num_beams=4)
    decoded = tokenizer.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=True)
    output = processor.postprocess_batch(decoded, lang='hin_Deva')
    return _restore_text(output[0] if output else '', values)


_COUNTS = {'once': 'एक बार', 'twice': 'दो बार', 'two to three times': 'दो से तीन बार',
           'three times': 'तीन बार', 'four times': 'चार बार'}
_STAGES = {
    'crown root initiation': 'क्राउन रूट बनने की अवस्था',
    'active tillering': 'सक्रिय कल्ले बनने की अवस्था',
    'flowering': 'फूल आने की अवस्था', 'grain filling': 'दाना भरने की अवस्था',
    'pod formation': 'फलियाँ बनने की अवस्था', 'pod development': 'फलियों के विकास की अवस्था',
    'panicle initiation': 'बाली बनने की शुरुआत', 'germination': 'अंकुरण',
}


def _offline_sentence(text: str) -> str | None:
    """Translate a few unambiguous instruction forms using only captured values."""
    sentence = text.strip().rstrip('.')
    count = r'once|twice|two to three times|three times|four times'
    match = re.fullmatch(r'Plough (' + count + r') with (?:an? )?(iron|disc) plough and ('
                         + count + r') with (?:a )?cultivator and prepare the land to a fine tilth',
                         sentence, re.I)
    if match:
        first, tool, second = (s.lower() for s in match.groups())
        tool_hi = {'iron': 'लोहे के हल', 'disc': 'डिस्क हल'}[tool]
        return f'{tool_hi} से {_COUNTS[first]} और कल्टीवेटर से {_COUNTS[second]} जुताई करके मिट्टी को भुरभुरा बनाएं।'
    match = re.fullmatch(r'Spread (\d+(?:\.\d+)?)\s*(t|kg)/ha of (?:farmyard manure|compost)'
                         r'(?: or compost)? on the unploughed field and incorporate (?:in|into) the soil',
                         sentence, re.I)
    if match:
        amount, unit = match.groups()
        material = 'गोबर की सड़ी खाद या कम्पोस्ट' if 'or compost' in sentence.lower() else (
            'गोबर की सड़ी खाद' if 'farmyard manure' in sentence.lower() else 'कम्पोस्ट')
        return f'बिना जुते खेत में {amount} {"टन" if unit.lower() == "t" else "किग्रा"}/हेक्टेयर {material} डालकर मिट्टी में मिलाएं।'
    match = re.fullmatch(r'If soil test recommendation is not available, adopt a blanket recommendation of '
                         r'([\d:]+)\s*NPK\s*kg/ha', sentence, re.I)
    if match:
        return f'मिट्टी की जांच की सिफारिश उपलब्ध न हो तो {match.group(1)} NPK किग्रा/हेक्टेयर की सामान्य मात्रा अपनाएं।'
    match = re.fullmatch(r'Apply (\d+(?:\.\d+)?)\s*kg\s*ZnSO\s*4,\s*(\d+(?:\.\d+)?)\s*kg\s*S '
                         r'basally for soils having Zn and S deficiencies', sentence, re.I)
    if match:
        zinc, sulphur = match.groups()
        return f'जिंक और गंधक की कमी वाली मिट्टी में {zinc} किग्रा जिंक सल्फेट और {sulphur} किग्रा गंधक बुवाई के समय दें।'
    match = re.fullmatch(r'Treat the seeds with ([A-Za-z -]+(?: or [A-Za-z -]+)?) at '
                         r'(\d+(?:\.\d+)?)\s*g/kg of seeds (\d+) hours before sowing', sentence, re.I)
    if match:
        names, dose, hours = match.groups()
        names = re.sub(r'\s+or\s+', ' या ', names, flags=re.I)
        return f'बुवाई से {hours} घंटे पहले बीज को {names} से {dose} ग्राम/किग्रा बीज की दर से उपचारित करें।'
    match = re.fullmatch(r'Apply remaining (half|one third|one fourth) of (N|P|K) at '
                         r'([A-Za-z ]+) stage\s*\(([^()]+)\)', sentence, re.I)
    if match:
        fraction, nutrient, stage, timing = match.groups()
        stage_hi = _STAGES.get(stage.lower())
        if stage_hi:
            nutrient_hi = {'N': 'नाइट्रोजन', 'P': 'फॉस्फोरस', 'K': 'पोटाश'}[nutrient.upper()]
            fraction_hi = {'half': 'आधी', 'one third': 'एक तिहाई', 'one fourth': 'एक चौथाई'}[fraction.lower()]
            timing = re.sub(r'\bdays after sowing\b', 'दिन बाद बुवाई के', timing, flags=re.I)
            if timing.endswith('दिन बाद बुवाई के'):
                timing = 'बुवाई के ' + re.sub(r'\s+बुवाई के$', '', timing)
            return f'{nutrient_hi} की बची हुई {fraction_hi} मात्रा {stage_hi} में दें ({timing})।'
    match = re.fullmatch(r'([A-Za-z ]+?)(?:\s*:\s*|\s*\()([\d–-]+)\s*days after sowing\)?', sentence, re.I)
    if match:
        stage, timing = match.groups()
        stage_hi = _STAGES.get(stage.strip().lower().removesuffix(' stage'))
        if stage_hi:
            return f'{stage_hi} में, बुवाई के {timing} दिन बाद।'
    return None


def translate_fragments(texts: list[str]) -> tuple[list[str | None], dict]:
    """Translate independently, retaining a failure for each unavailable fragment."""
    from app.hindi_translation import _setting
    from app.guide_composer import compose_sentence
    from app.guide_operations import compose_operation
    if _setting('KISAANAI_HINDI_TRANSLATION', '1').lower() in {'0', 'false', 'no'}:
        return [None] * len(texts), {'providers_used': [], 'failure_reasons': ['translation_disabled']}
    texts = [_expand_abbreviations(t) for t in texts]
    translated: list[str | None] = [
        _offline_sentence(text) or compose_sentence(text) or compose_operation(text)
        for text in texts
    ]
    providers = ['guide_rules'] if any(value is not None for value in translated) else []
    failures = []
    azure = (_setting('AZURE_TRANSLATOR_KEY') or _setting('AZURE_TRANSLATOR_API_KEY')) if azure_cutoff.before_cutoff() else ''
    if azure:
        region = _setting('AZURE_TRANSLATOR_REGION')
        # Azure's request limit is 50,000 characters across the batch.
        batch, count = [], 0
        def send_batch(indices):
            try:
                outputs = _azure_batch([texts[i] for i in indices], azure, region)
                for i, output in zip(indices, outputs):
                    translated[i] = output
                if any(outputs) and 'azure' not in providers:
                    providers.append('azure')
                if not all(outputs):
                    failures.append('azure_invalid_output')
            except (OSError, ValueError, TypeError, KeyError, HTTPError, URLError):
                failures.append('azure_unavailable')
        for i, text in enumerate(texts):
            if translated[i] is not None:
                continue
            if batch and (len(batch) >= 50 or count + len(text) > 40000):
                send_batch(batch)
                batch, count = [], 0
            batch.append(i)
            count += len(text)
        if batch:
            send_batch(batch)
    sarvam = _setting('SARVAM_API_KEY')
    if sarvam:
        for i, text in enumerate(texts):
            if translated[i] is not None:
                continue
            try:
                translated[i] = _sarvam_one(text, sarvam)
                if 'sarvam' not in providers:
                    providers.append('sarvam')
            except (OSError, ValueError, TypeError, KeyError, HTTPError, URLError) as exc:
                failures.append('sarvam_unavailable')
                # Authentication, quota and connectivity failures affect every
                # following fragment, so avoid repeatedly calling the service.
                if isinstance(exc, (OSError, HTTPError, URLError)):
                    break
    hf = _setting('HF_TOKEN')
    if hf:
        for i, text in enumerate(texts):
            if translated[i] is not None:
                continue
            try:
                translated[i] = _indic_one(text, hf)
                if 'indictrans2' not in providers:
                    providers.append('indictrans2')
            except Exception:
                failures.append('indictrans2_unavailable')
                break
    return translated, {'providers_used': providers, 'failure_reasons': list(dict.fromkeys(failures))}


def _sentences(text: str) -> list[str]:
    """Split lists and sentences without breaking decimal doses or formulas."""
    text = re.sub(r'[•\x83]', '\n', text)
    # PDF text sometimes loses the full stop between a rate and the next
    # instruction. Keep the units with the first instruction.
    text = re.sub(r'(?<=kg/ha)\s+(?=Apply\s)', '\n', text)
    text = re.sub(r'(?<!\S)(?:\([ivxIVX]+\)|[ivxIVX]+[.)]|\d{1,2}[.)])\s+', '\n', text)
    text = re.sub(r'(?<!\S)[a-z][)]\s+', '\n', text)
    text = re.sub(r'(?<!\S)(?:I|II|III|IV|V|VI)\s*=\s*', '\n', text)
    pieces = re.split(r'\n+|(?<=[.!?])\s+(?=[A-Z(])', text)
    return [_space(p) for p in pieces if len(_space(p)) > 3]


def _climate_table(text: str) -> tuple[str, str]:
    """Convert the guide's fixed five-column climate header into labelled values."""
    number = r'\d+(?:\s*[-–]\s*\d+)?'
    pattern = (r'^T_MaxoC\s+T_MinoC\s+Optimum\s+oC\s+Rainfall\s+mm\s+Altitude\s+m\s+MSL\s+'
               + r'\s+'.join('(' + number + ')' for _ in range(4)) + r'\s+((?:up to\s+)?' + number + r')\s*')
    match = re.match(pattern, text, re.I)
    if not match:
        return '', text
    high, low, optimum, rainfall, altitude = match.groups()
    summary = (f'अधिकतम तापमान {high}°C, न्यूनतम {low}°C, उपयुक्त तापमान {optimum}°C। '
               f'वर्षा {rainfall} मिमी और समुद्र तल से ऊँचाई {altitude.replace("up to", "अधिकतम")} मीटर।')
    return summary, text[match.end():].strip()


def _method_label(name: str) -> str:
    upper = name.upper()
    if upper.startswith('PACKAGE OF PRACTICES FOR '):
        variety = upper.split()[-1].lower()
        labels = {'tenai': 'कंगनी (Tenai)', 'samai': 'कुटकी (Samai)', 'varagu': 'कोदो (Varagu)'}
        return labels.get(variety, variety)
    if 'OYSTER MUSHROOM' in upper:
        return 'ऑयस्टर मशरूम'
    if 'MILKY MUSHROOM' in upper:
        return 'दूधिया मशरूम'
    if 'RICE FALLOW' in upper:
        return 'धान की कटाई के बाद खाली खेत में खेती'
    if 'WHEAT FALLOW' in upper:
        return 'गेहूं की कटाई के बाद खाली खेत में खेती'
    if 'SUPPLEMENTAL' in upper:
        return 'पूरक सिंचाई के साथ अर्ध-शुष्क सीधी बुवाई'
    if 'TRANSPLANTED PUDDLED' in upper:
        return 'पडलिंग के बाद रोपाई'
    if 'WET SEEDED' in upper:
        return 'गीली सीधी बुवाई'
    if 'DRY SEEDED' in upper and 'RAINFED' in upper:
        return 'वर्षा आधारित सूखी सीधी बुवाई'
    if 'DRY SEEDED' in upper:
        return 'सूखी सीधी बुवाई'
    if 'RAINFED' in upper:
        return 'वर्षा आधारित खेती'
    if 'IRRIGATED' in upper:
        return 'सिंचित खेती'
    if 'RATOON' in upper:
        return 'पेड़ी फसल'
    return name


def _is_input_table(section: Section) -> bool:
    if section.topic == 'nutrition':
        return True
    if section.topic in {'seed', 'protection', 'weeds'}:
        return bool(re.search(r'fungicide|insecticide|herbicide|spray|treat(?:ment)?|'
                              r'carbendazim|thiram|carboxin|captan|isoproturon', section.text, re.I))
    return False


def _section_label(section: Section) -> str:
    heading = section.heading.upper()
    if heading.startswith('TOP DRESSING'):
        return 'ऊपरी खाद'
    if heading.startswith(('FORMING BEDS', 'FORMING RIDGES', 'FORMATION OF RIDGES')):
        return 'क्यारियाँ और नालियाँ'
    if heading in {'SOWING', 'SOWING OF SEEDS', 'SOWING AND COVERING THE SEEDS'}:
        return 'बुवाई'
    if heading == 'TRANSPLANTING':
        return 'रोपाई'
    if heading == 'SPACING':
        return 'पौधों की दूरी'
    return LABELS[section.topic]


def _display_points(value: str) -> list[str]:
    """Keep separate translated sentences on separate bullet lines."""
    for pattern, formula in ((r'\bP\s*2\s*O\s*5\b', 'P2O5'), (r'\bK\s*2\s*O\b', 'K2O'),
                             (r'\bZnSO\s*4\b', 'ZnSO4'), (r'\bFeSO\s*4\b', 'FeSO4')):
        value = re.sub(pattern, formula, value, flags=re.I)
    return [part.strip(' \t\n-•') for part in re.split(r'(?<=।)\s+|\n+', value)
            if part.strip(' \t\n-•')]


def render_guide(crop_label: str, sections: list[Section], method: str = '') -> dict:
    """Compose a farmer-facing guide, keeping verbatim evidence out of the answer."""
    from app.guide_composer import compose_seed_rate, compose_varieties, water_schedule
    fragments, units = [], []
    for section in sections:
        prefix, body = _climate_table(section.text) if section.topic == 'climate' else ('', section.text)
        if section.topic == 'variety' and (varieties := compose_varieties(body)):
            units.append((section, [('composed', varieties)]))
            continue
        if section.topic == 'seed_rate' and (rate := compose_seed_rate(body)):
            units.append((section, [('composed', rate)]))
            continue
        water_points = []
        if section.topic == 'water':
            water_points, body = water_schedule(_expand_abbreviations(body))
        parts = [('composed', prefix)] if prefix else []
        for sentence in _sentences(body):
            if sentence == '@@WATER_STAGES@@':
                parts.extend(('composed', point) for point in water_points)
            elif re.search(r'[A-Za-z]', sentence):
                parts.append(('translate', len(fragments)))
                fragments.append(sentence)
            elif re.search(r'[\u0900-\u097f]', sentence):
                parts.append(('composed', sentence))
        units.append((section, parts))
    translated, info = translate_fragments(fragments)
    by_phase, table, evidence = {}, [], []
    missing = sum(value is None for value in translated)
    for section, parts in units:
        failed = any(kind == 'translate' and translated[value] is None for kind, value in parts)
        values = [value if kind == 'composed' else translated[value] for kind, value in parts]
        lines = [point for value in values if value for point in _display_points(value)]
        page = (str(section.first_page) if section.first_page == section.last_page
                else f'{section.first_page}–{section.last_page}')
        evidence.append({'heading': section.heading, 'text': section.text,
                         'first_page': section.first_page, 'last_page': section.last_page,
                         'translation_failed': failed})
        if not lines:
            continue
        label = _section_label(section)
        if _is_input_table(section):
            table.append((label, '<br>'.join(lines).replace('|', '\\|'), page))
        else:
            by_phase.setdefault(PHASE[section.topic], []).append((label, lines, page))
    crop_name = crop_label[:-1] + 'े' if crop_label.endswith('ा') else crop_label
    lines = [f'## {crop_name} की खेती का चरणबद्ध मार्गदर्शन', '']
    if method:
        lines.extend([f'**चुनी गई पद्धति** – {_method_label(method)}', ''])
    for step, phase in enumerate(sorted(by_phase), 1):
        lines.extend([f'### {step}. {PHASE_LABELS[phase]}', ''])
        for label, points, page in by_phase[phase]:
            if len(points) == 1:
                lines.append(f'- **{label}** – {points[0]} [PDF पृष्ठ {page}]')
            else:
                lines.append(f'- **{label}** [PDF पृष्ठ {page}]')
                lines.extend(f'  - {point}' for point in points)
        lines.append('')
    if table:
        lines.extend(['### खाद, उर्वरक और रसायन', '',
                      '| उपयोग | मात्रा और तरीका | स्रोत |', '|---|---|---|'])
        lines.extend(f'| {label} | {value} | PDF पृष्ठ {page} |' for label, value, page in table)
        lines.extend(['', 'रसायनों का उपयोग वर्तमान पंजीकृत उत्पाद के लेबल और स्थानीय कृषि सलाह के अनुसार करें।', ''])
    if missing:
        lines.extend(['कुछ निर्देशों का हिंदी रूप उपलब्ध नहीं हो सका। उनके मूल अंश नीचे English source chunks में देखें।', ''])
    has_guidance = bool(by_phase or table)
    status = 'translated' if not missing else 'partial' if has_guidance else 'fallback'
    translation = {'provider': '+'.join(info['providers_used']) or 'none', 'status': status,
                   'version': 'structured-guide-v2', 'translated_fragments': len(translated) - missing,
                   'omitted_fragments': missing}
    if not info['providers_used'] and any(kind == 'composed' for _, parts in units for kind, _ in parts):
        translation['provider'] = 'guide_rules'
    if missing:
        translation['reason'] = ', '.join(info['failure_reasons']) or 'translation_not_configured'
    return {'answer': '\n'.join(lines).strip(), 'translation': translation, 'guide_evidence': evidence}
