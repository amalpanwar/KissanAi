"""Hindi forms for common, unambiguous cultivation instructions.

Only full-sentence matches are used. Unmatched text goes to the translation
providers, so a condition or quantity cannot be silently dropped.
"""
from __future__ import annotations

import re


_NUMBER = r'\d+(?:\.\d+)?(?:\s*(?:[-–]|to)\s*\d+(?:\.\d+)?)?'
_COUNTS = {'once': 'एक बार', 'twice': 'दो बार', 'three times': 'तीन बार',
           'two to three times': 'दो से तीन बार'}
_TOOLS = {'iron': 'लोहे के हल', 'country': 'देसी हल', 'disc': 'डिस्क हल'}
_WATER_STAGES = {'flowering': 'फूल आने', 'germination': 'अंकुरण',
                 'tillering': 'कल्ले बनने', 'grain filling': 'दाना भरने'}


def compose_operation(sentence: str) -> str | None:
    """Compose only operations whose source conditions can be retained."""
    result = _compose_operation(sentence)
    return re.sub(r'(?<=\d)\s+to\s+(?=\d)', '–', result, flags=re.I) if result else None


def _compose_operation(sentence: str) -> str | None:
    s = re.sub(r'\s+', ' ', sentence).strip().rstrip('.').strip()
    # Section labels can appear at the beginning of an extracted instruction.
    s = re.sub(r'^(?:Seed treatment|Field preparation|Water management|Harvesting|'
               r'Top dressing)\s*:\s*', '', s, flags=re.I)
    m = re.fullmatch(
        r'Treat the seeds? with any one of the following fungicides\s+'
        r'([A-Za-z]+)\s*@\s*(' + _NUMBER + r')\s*g/kg of seeds?,\s*'
        r'([A-Za-z]+)\s*@\s*(' + _NUMBER + r')\s*g/kg of seeds? or '
        r'([A-Za-z]+)\s*@\s*(' + _NUMBER + r')\s*g/kg of seeds?', s, re.I)
    if m:
        return (f'प्रति किग्रा बीज के लिए {m[1]} {m[2]} ग्राम, {m[3]} {m[4]} ग्राम '
                f'या {m[5]} {m[6]} ग्राम में से किसी एक कवकनाशी से बीज का उपचार करें।')
    m = re.fullmatch(r'Seed treatment with ([A-Za-z]+) or ([A-Za-z]+)\s*@\s*('
                     + _NUMBER + r')\s*g/kg of seed(?:s)?(?: for the control of (.+))?', s, re.I)
    if m and not m[4]:
        return f'प्रति किग्रा बीज पर {m[1]} या {m[2]} {m[3]} ग्राम की दर से बीज उपचार करें।'
    counts = '|'.join(_COUNTS)
    m = re.fullmatch(r'Plough with an? (iron|country|disc) plough (' + counts
                     + r') and with (?:a )?(iron|country|disc) plough (' + counts + r')', s, re.I)
    if m:
        a, n, b, k = (v.lower() for v in m.groups())
        return f'{_TOOLS[a]} से {_COUNTS[n]} और {_TOOLS[b]} से {_COUNTS[k]} जुताई करें।'
    m = re.fullmatch(r'Plough the field with (?:a )?(iron|disc|country) plough (' + counts
                     + r') followed by cultivator ploughing (' + counts + r')'
                     r'(?:,? after spreading (farmyard manure|compost|farmyard manure or compost)'
                     r' till a fine tilth is obtained)?', s, re.I)
    if m:
        tool, first, second, organic = m.groups()
        prefix = 'जुताई से पहले जैविक खाद या कम्पोस्ट डालें। ' if organic else ''
        if organic and organic.lower() != 'farmyard manure or compost':
            prefix = 'जुताई से पहले ' + ('गोबर की सड़ी खाद' if organic.lower() == 'farmyard manure' else 'कम्पोस्ट') + ' डालें। '
        return (prefix + f'{_TOOLS[tool.lower()]} से {_COUNTS[first.lower()]} और कल्टीवेटर से '
                f'{_COUNTS[second.lower()]} जुताई करके मिट्टी भुरभुरी बनाएँ।')
    m = re.fullmatch(r'Plough the land during summer to economize the water requirement '
                     r'for initial preparation of land', s, re.I)
    if m:
        return 'खेत की शुरुआती तैयारी में पानी बचाने के लिए गर्मियों में जुताई करें।'
    m = re.fullmatch(r'Apply NPK fertilizers as per soil test recommendations as far as possible', s, re.I)
    if m:
        return 'जहाँ संभव हो, मिट्टी की जाँच की सिफारिश के अनुसार NPK उर्वरक दें।'
    m = re.fullmatch(r'If soil test is not done, follow blanket recommendation of NPK @\s*'
                     r'([\d:]+)\s*kg/ha', s, re.I)
    if m:
        return f'मिट्टी की जाँच न हुई हो तो NPK की सामान्य सिफारिश {m[1]} किग्रा/हेक्टेयर अपनाएँ।'
    m = re.fullmatch(r'Apply ([A-Za-z][A-Za-z -]+) \((' + _NUMBER
                     + r')\s*kg/ha\) along the furrows and incorporate with hand hoe', s, re.I)
    if m:
        return f'{m[1]} {m[2]} किग्रा/हेक्टेयर नालियों में डालकर हाथ की कुदाल से मिट्टी में मिलाएँ।'
    m = re.fullmatch(r'Take seed material from short crop \((' + _NUMBER
                     + r') months age\) free from pests and diseases incidence', s, re.I)
    if m:
        return f'बीज सामग्री के लिए {m[1]} महीने की ऐसी फसल चुनें जिसमें रोग या कीट न हों।'
    if re.fullmatch(r'Detrash the cane with hand before setts preparation', s, re.I):
        return 'सेट बनाने से पहले गन्ने की सूखी पत्तियाँ हाथ से हटाएँ।'
    if re.fullmatch(r'Plough the land and bring it to the fine tilth', s, re.I):
        return 'जुताई करके खेत की मिट्टी भुरभुरी बनाएँ।'
    m = re.fullmatch(r'After harvest of the paddy crop, form irrigation and drainage channels of ('
                     + _NUMBER + r')\s*cm depth and (' + _NUMBER
                     + r')\s*cm width at intervals of (' + _NUMBER
                     + r')\s*m across the field and along the field borders', s, re.I)
    if m:
        return (f'धान की कटाई के बाद खेत में हर {m[3]} मीटर पर और किनारों पर सिंचाई व जलनिकासी की नालियाँ '
                f'बनाएँ। नालियाँ {m[1]} सेमी गहरी और {m[2]} सेमी चौड़ी रखें।')
    m = re.fullmatch(r'Form ridges and furrows(?: with a spacing of| \(using \d+ ridges\)) ('
                     + _NUMBER + r')\s*m long and (' + _NUMBER + r')\s*cm apart', s, re.I)
    if m:
        group = re.search(r'\(using (\d+) ridges\)', s, re.I)
        count = f'हर समूह में {group[1]} मेड़ें रखें। ' if group else ''
        return count + f'मेड़ें और नालियाँ {m[1]} मीटर लंबी और {m[2]} सेमी की दूरी पर बनाएँ।'
    m = re.fullmatch(r'Form ridges and furrows with a spacing of (' + _NUMBER
                     + r')\s*cm between rows with spade', s, re.I)
    if m:
        return f'फावड़े से मेड़ें और नालियाँ बनाएँ। कतारों के बीच {m[1]} सेमी की दूरी रखें।'
    m = re.fullmatch(r'If pulses is intercropped, form ridges and furrows ('
                     + _NUMBER + r')\s*m long and (' + _NUMBER + r')\s*cm apart', s, re.I)
    if m:
        return f'दलहनी फसल साथ उगाने पर मेड़ें और नालियाँ {m[1]} मीटर लंबी और {m[2]} सेमी दूर बनाएँ।'
    m = re.fullmatch(r'If ridge planting is not followed, form beds of the size ('
                     + _NUMBER + r')\s*m(?:2|²) or (' + _NUMBER
                     + r')\s*m(?:2|²) depending upon water availability', s, re.I)
    if m:
        return f'मेड़ों पर बुवाई न करने पर पानी की उपलब्धता के अनुसार {m[1]} या {m[2]} वर्ग मीटर की क्यारियाँ बनाएँ।'
    if re.fullmatch(r'Form irrigation channels', s, re.I):
        return 'सिंचाई के लिए नालियाँ बनाएँ।'
    m = re.fullmatch(r'Apply (?:farmyard manure|FYM) at (' + _NUMBER + r')\s*(t|kg)/ha or compost '
                     r'(' + _NUMBER + r')\s*(t|kg)/\s*ha or filter press mud at ('
                     + _NUMBER + r')\s*(t|kg)/ha before the last ploughing under gardenland conditions', s, re.I)
    if m:
        units = {'t': 'टन', 'kg': 'किग्रा'}
        return (f'गार्डनलैंड में अंतिम जुताई से पहले प्रति हेक्टेयर {m[1]} {units[m[2].lower()]} गोबर की सड़ी खाद, '
                f'{m[3]} {units[m[4].lower()]} कम्पोस्ट या {m[5]} {units[m[6].lower()]} फिल्टर प्रेस मड दें।')
    m = re.fullmatch(r'Apply (' + _NUMBER + r')\s*(kg|t) of (?:farmyard manure|FYM) or compost '
                     r'and incorporate by ploughing', s, re.I)
    if m:
        unit = 'किग्रा' if m[2].lower() == 'kg' else 'टन'
        return f'{m[1]} {unit} गोबर की सड़ी खाद या कम्पोस्ट डालकर जुताई से मिट्टी में मिलाएँ।'
    m = re.fullmatch(r'Spread (' + _NUMBER + r')\s*(t|kg)/ha of '
                     r'(farmyard manure|compost)(?: or (compost|composted coir pith))?'
                     r'(?: or (composted coir pith))?'
                     r' uniformly on unploughed soil', s, re.I)
    if m:
        units = {'t': 'टन', 'kg': 'किग्रा'}
        materials = {'farmyard manure': 'गोबर की सड़ी खाद', 'compost': 'कम्पोस्ट',
                     'composted coir pith': 'कम्पोस्ट की हुई नारियल की जटा का चूरा'}
        names = [materials[m[3].lower()]]
        if m[4]:
            names.append(materials[m[4].lower()])
        if m[5]:
            names.append(materials[m[5].lower()])
        return f'बिना जुताई वाली मिट्टी पर {(" या ".join(names))} {m[1]} {units[m[2].lower()]}/हेक्टेयर की दर से समान रूप से फैलाएँ।'
    if re.fullmatch(r'Select healthy setts for planting', s, re.I):
        return 'रोपण के लिए स्वस्थ सेट चुनें।'
    m = re.fullmatch(r'Place the setts along the centre of the furrows, accommodating ('
                     + _NUMBER + r') buds/metre length', s, re.I)
    if m:
        return f'नालियों के बीच में सेट रखें और प्रति मीटर {m[1]} कलियाँ रखें।'
    if re.fullmatch(r'Keep the buds in the lateral position and press gently beneath the soil in the furrow', s, re.I):
        return 'कलियों को बगल की ओर रखते हुए सेट को नाली की मिट्टी में हल्के से दबाएँ।'
    m = re.fullmatch(r'Fill the gaps, if any, within (' + _NUMBER
                     + r') days after planting with sprouted setts', s, re.I)
    if m:
        return f'खाली जगहों को रोपण के {m[1]} दिन के भीतर अंकुरित सेट से भरें।'
    m = re.fullmatch(r'Mulch the ridges uniformly with cane trash to a thickness of ('
                     + _NUMBER + r')\s*cm within a week after planting', s, re.I)
    if m:
        return f'रोपण के एक सप्ताह के भीतर मेड़ों पर गन्ने की सूखी पत्तियों की {m[1]} सेमी मोटी परत बिछाएँ।'
    m = re.fullmatch(r'Apply (?:the )?half of (?:the )?dose of N on (?:the )?('
                     + _NUMBER + r') day of sowing along the furrows evenly and cover it with soil', s, re.I)
    if m:
        return f'बुवाई के {m[1]}वें दिन नाइट्रोजन की आधी मात्रा नालियों में समान रूप से देकर मिट्टी से ढकें।'
    m = re.fullmatch(r'Place the remaining (half|quarter) of N on the (' + _NUMBER
                     + r') day of sowing', s, re.I)
    if m:
        fraction = {'half': 'आधी', 'quarter': 'एक चौथाई'}[m[1].lower()]
        return f'नाइट्रोजन की बची हुई {fraction} मात्रा बुवाई के {m[2]}वें दिन दें।'
    m = re.fullmatch(r'Top dress the nitrogen at (' + _NUMBER + r') and (' + _NUMBER
                     + r') days after (transplanting|direct sowing|sowing)'
                     r'(?: or (transplanting|direct sowing|sowing))?', s, re.I)
    if m:
        basis = 'या '.join('रोपाई' if v.lower() == 'transplanting' else 'बुवाई'
                          for v in m.groups()[2:] if v)
        return f'{basis} के {m[1]} और {m[2]} दिन बाद ऊपरी खाद के रूप में नाइट्रोजन दें।'
    m = re.fullmatch(r'Apply (?:FYM|farmyard manure) at (' + _NUMBER + r')\s*(t|kg)/ha or compost '
                     r'(' + _NUMBER + r')\s*(t|kg)/ha before the last ploughing '
                     r'under (gardenland|wetland) conditions', s, re.I)
    if m:
        units = {'t': 'टन', 'kg': 'किग्रा'}
        land = {'gardenland': 'गार्डनलैंड', 'wetland': 'जलभराव वाली भूमि'}[m[5].lower()]
        return (f'{land} में अंतिम जुताई से पहले {m[1]} {units[m[2].lower()]}/हेक्टेयर गोबर की सड़ी खाद '
                f'या {m[3]} {units[m[4].lower()]}/हेक्टेयर कम्पोस्ट दें।')
    m = re.fullmatch(r'Select (' + _NUMBER + r') cents \((' + _NUMBER
                     + r'\s*m(?:2|²))\) of land area near to water source for raising seedlings for one hectare', s, re.I)
    if m:
        return f'एक हेक्टेयर के लिए पौध तैयार करने हेतु जलस्रोत के पास {m[1]} सेंट ({m[2]}) भूमि चुनें।'
    m = re.fullmatch(r'Form ridges and furrows providing sufficient irrigation channels', s, re.I)
    if m:
        return 'मेड़ें और नालियाँ बनाएँ तथा सिंचाई के लिए पर्याप्त रास्ते रखें।'
    m = re.fullmatch(r'The ridges should be (' + _NUMBER + r')\s*m long and (' + _NUMBER + r')\s*cm apart', s, re.I)
    if m:
        return f'मेड़ें {m[1]} मीटर लंबी और {m[2]} सेमी की दूरी पर बनाएँ।'
    m = re.fullmatch(r'Adopt a spacing of (' + _NUMBER + r')\s*cm between plants in the rows '
                     r'which are (' + _NUMBER + r')\s*cm apart', s, re.I)
    if m:
        return f'कतारों के बीच {m[2]} सेमी और पौधों के बीच {m[1]} सेमी की दूरी रखें।'
    m = re.fullmatch(r'Dibble the seeds at a depth of (' + _NUMBER + r')\s*cm along the furrow '
                     r'in which fertilizers are placed and cover with soil', s, re.I)
    if m:
        return f'उर्वरक वाली नाली में बीज {m[1]} सेमी गहराई पर बोकर मिट्टी से ढकें।'
    m = re.fullmatch(r'Germination phase \((' + _NUMBER + r') days\)\s*:\s*Provide shallow wetting with ('
                     + _NUMBER + r') to (' + _NUMBER + r')\s*cm depth of water at shorter intervals '
                     r'especially for sandy soil for enhancing the germination', s, re.I)
    if m:
        return (f'अंकुरण की अवस्था ({m[1]} दिन) में, खासकर रेतीली मिट्टी में, कम अंतराल पर '
                f'{m[2]} से {m[3]} सेमी गहराई तक हल्की सिंचाई करें।')
    m = re.fullmatch(r'Apply water at (flowering|germination|tillering|grain filling)', s, re.I)
    if m:
        return f'{_WATER_STAGES[m[1].lower()]} की अवस्था में सिंचाई करें।'
    m = re.fullmatch(r'Drain the water (' + _NUMBER + r') to (' + _NUMBER + r') hrs after sowing', s, re.I)
    if m:
        return f'बुवाई के {m[1]} से {m[2]} घंटे बाद पानी निकाल दें।'
    m = re.fullmatch(r'Early varieties have to be harvested at (' + _NUMBER
                     + r') months age and mid-season varieties at (' + _NUMBER + r') months age', s, re.I)
    if m:
        return f'अगेती किस्मों की कटाई {m[1]} महीने और मध्यम अवधि की किस्मों की {m[2]} महीने में करें।'
    if re.fullmatch(r'Cut the cane to the ground level for both plant and ratoon crops', s, re.I):
        return 'मुख्य और पेड़ी दोनों फसलों में गन्ने को जमीन की सतह के पास से काटें।'
    if re.fullmatch(r'Cut the earheads separately', s, re.I):
        return 'बालियों को अलग-अलग काटें।'
    if re.fullmatch(r'Dry the earheads', s, re.I):
        return 'बालियों को सुखाएँ।'
    return None
