from typing import List
import spacy


_nlp = spacy.load("en_core_web_sm")


def extract_claims(text: str) -> List[str]:
    """
    Extracts key claims from input text.
    Strategy: each sentence with a verb becomes a claim.
    If nothing is extracted, the whole text is one claim.
    """
    doc = _nlp(text)
    claims: List[str] = []

    for sent in doc.sents:
        sent_text = sent.text.strip()
        if not sent_text:
            continue
        has_verb = any(token.pos_ == "VERB" for token in sent)
        if has_verb and len(sent_text) > 10:
            claims.append(sent_text)

    if not claims and text.strip():
        claims.append(text.strip())

    return claims
