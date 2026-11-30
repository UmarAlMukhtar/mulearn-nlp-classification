"""Extract contact information from the three sample résumés."""

import json
import re
from pathlib import Path


EMAIL_TOKEN = re.compile(r"[\w.!#$%&'*+/=?^`{|}~@-]+")
EMAIL_ATOM = r"[A-Za-z0-9!#$%&'*+/=?^`{|}~_-]+"
DOMAIN_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
EMAIL = re.compile(rf"{EMAIL_ATOM}(?:\.{EMAIL_ATOM})*@(?:{DOMAIN_LABEL}\.)+[A-Za-z]{{2,63}}")

PHONE_CANDIDATE = re.compile(
    r"(?<![\w+@])(?:(?P<international>\+)|(?:phone|tel(?:ephone)?)\b[ \t]*:?[ \t]*)"
    r"(?P<number>[0-9(][0-9(). \t-]*)",
    re.IGNORECASE,
)
INTERNATIONAL_PHONE = re.compile(r"[1-9][0-9]*(?:[ .-][0-9]+|[ .-]?\([0-9]+\)[0-9]*)*")
US_PHONE = re.compile(r"(?:\([2-9][0-9]{2}\)|[2-9][0-9]{2})[ .-]?[2-9][0-9]{2}[ .-]?[0-9]{4}")
SAMPLE_FILENAMES = ("avery-morgan.txt", "jordan-lee.txt", "riley-patel.txt")


def extract_contacts(text: str) -> dict[str, list[str]]:
    emails = {}
    for match in EMAIL_TOKEN.finditer(text):
        address = match.group().rstrip(".")
        if EMAIL.fullmatch(address):
            emails.setdefault(address, None)

    # The phone patterns check formatting and digit counts only.
    phones = {}
    for match in PHONE_CANDIDATE.finditer(text):
        number = match.group("number").rstrip(" \t.")
        end = match.start("number") + len(number)
        if re.match(r"[\w+@]", text[end:end + 1]):
            continue

        digits = re.sub(r"[^0-9]", "", number)
        if match.group("international"):
            if 8 <= len(digits) <= 15 and INTERNATIONAL_PHONE.fullmatch(number):
                phones.setdefault(f"+{digits}", None)
        elif US_PHONE.fullmatch(number):
            phones.setdefault(f"+1{digits}", None)

    return {"emails": list(emails), "phones": list(phones)}


def main() -> None:
    root = Path(__file__).resolve().parent
    records = []
    for filename in SAMPLE_FILENAMES:
        sample = root / "samples" / "resumes" / filename
        try:
            contacts = extract_contacts(sample.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise SystemExit(f"Missing sample résumé: {sample}") from None
        records.append({"filename": filename, **contacts})

    (root / "output.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
