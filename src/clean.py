"""Clean ticket text and mask personal details."""
import re

MASKS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"), "[IP]"),
    (re.compile(r"\+?\d[\d\s-]{8,}\d"), "[PHONE]"),
]


def mask_pii(text):
    """Replace emails, IP addresses and phone numbers with tags."""
    for pattern, tag in MASKS:
        text = pattern.sub(tag, text)
    return text


def clean_text(text):
    """Lowercase, mask personal data, and tidy spaces."""
    text = str(text).lower()
    text = mask_pii(text)            # tags stay in capitals, e.g. [EMAIL]
    text = re.sub(r"\s+", " ", text).strip()
    return text


if __name__ == "__main__":
    sample = "Hi team,  user john.doe@acme.com on 10.2.33.4 cannot LOGIN, call +91 98450 12345"
    print("Input: ", sample)
    print("Output:", clean_text(sample))
