
import re


ABBREVIATION_PATTERN = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|Rs)\.",
    flags=re.IGNORECASE,
)

DECIMAL_PATTERN = re.compile(
    r"(?<=\d)\.(?=\d)"
)

SENTENCE_PATTERN = re.compile(
    r"""[^.!?।॥]+(?:[.!?।॥]+["'”’)\]]*)?"""
    r"""|[.!?।॥]+["'”’)\]]*"""
)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def get_dot_placeholder(text: str) -> str:
    placeholder = "<DOT>"

    while placeholder in text:
        placeholder = "_" + placeholder

    return placeholder


def protect_punctuation(
    text: str,
    placeholder: str,
) -> str:

    text = ABBREVIATION_PATTERN.sub(
        lambda match: match.group().replace(
            ".", placeholder
        ),
        text,
    )

    return DECIMAL_PATTERN.sub(placeholder, text)


def restore_punctuation(
    text: str,
    placeholder: str,
) -> str:

    return text.replace(placeholder, ".")


def detect_sentences(text: str) -> list[str]:

    matches = SENTENCE_PATTERN.findall(text)

    return [
        sentence.strip()
        for sentence in matches
        if sentence.strip()
    ]


def split_sentences(text: str) -> list[str]:

    if not text.strip():
        return []

    placeholder = get_dot_placeholder(text)

    paragraphs = re.split(
        r"(?:\r?\n)[ \t]*(?:\r?\n)+",
        text.strip(),
    )

    sentences: list[str] = []

    for paragraph in paragraphs:

        normalized = normalize_text(paragraph)

        if not normalized:
            continue

        protected = protect_punctuation(
            normalized,
            placeholder,
        )

        candidates = detect_sentences(protected)

        for candidate in candidates:

            restored = restore_punctuation(
                candidate,
                placeholder,
            )

            sentences.append(restored)

    return sentences
