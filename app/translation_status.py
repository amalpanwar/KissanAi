"""Render the same translation diagnostics for fresh and replayed chat answers."""
def render_translation_status(st, info):
    if not info:
        st.caption('इस पुराने उत्तर का अनुवाद रिकॉर्ड उपलब्ध नहीं है। जाँच के लिए सवाल दोबारा पूछें।')
        return
    status = info.get('status')
    captions = {
        'not_needed': 'फसल-गाइड का उत्तर सीधे हिंदी में तैयार हुआ; अलग अनुवाद की जरूरत नहीं पड़ी।',
        'not_configured': 'हिंदी अनुवाद के लिए Azure Translator, Sarvam या IndicTrans2 की सेटिंग कॉन्फ़िगर नहीं है।',
        'disabled': 'हिंदी अनुवाद बंद है। मूल उत्तर दिखाया गया है।',
        'fallback': 'हिंदी अनुवाद पूरा नहीं हुआ; मूल उत्तर दिखाया गया है।',
        'source_answer_fallback': 'हिंदी अनुवाद पूरा नहीं हुआ; स्रोत-अंशों पर आधारित मूल उत्तर दिखाया गया है।',
        'partial': 'कुछ अंशों का हिंदी अनुवाद नहीं हुआ; वे अंश मूल भाषा में दिखाए गए हैं।',
    }
    if info.get('version') == 'structured-guide-v2':
        captions['partial'] = 'कुछ निर्देशों का हिंदी रूप उपलब्ध नहीं है। मूल अंश स्रोत पैनल में हैं।'
        captions['fallback'] = 'इस गाइड के निर्देशों का हिंदी रूप उपलब्ध नहीं है। मूल अंश स्रोत पैनल में हैं।'
    if status in captions:
        st.caption(captions[status])
    with st.expander('हिंदी अनुवाद की स्थिति'):
        # Show only non-sensitive, stable fields, never service bodies or credentials.
        st.json({k: info[k] for k in ('provider', 'model', 'version', 'status', 'reason', 'failed_fragments', 'translated_fragments', 'omitted_fragments', 'failure_reason', 'providers_used', 'provider_failures', 'untranslated_fragments') if k in info})
