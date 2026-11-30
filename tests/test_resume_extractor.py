import unittest

from resume_extractor import extract_contacts


class ResumeExtractorTests(unittest.TestCase):
    def test_normalizes_numbers_and_keeps_first_seen_order(self):
        text = (
            "Tel: (202) 555-0102\n"
            "Avery <avery+work@example.com>, avery+work@example.com.\n"
            "+1 (202) 555-0102\n"
            "Phone: 202-555-0103\n"
            "Backup: +1 (202) 555-0101. avery.alt@example.org\n"
        )
        self.assertEqual(
            extract_contacts(text),
            {
                "emails": ["avery+work@example.com", "avery.alt@example.org"],
                "phones": ["+12025550102", "+12025550103", "+12025550101"],
            },
        )

    def test_ignores_malformed_contacts_and_unlabelled_numbers(self):
        text = (
            "ID: 2025550102\n"
            "Dates: 2026-11-30, 2026-11-3012\n"
            "bad@@example.com bad..name@example.com bad@example..com\n"
            "bad@-example.com bad@example.com_extra\n"
            "Phone: 2026-11-3012\n"
            "Phone: 202-555-01020\n"
            "Phone: (202 555-0103\n"
            "Backup: +1 2025\n"
            "Backup: +012345678\n"
            "Backup: +1234567890123456\n"
        )
        self.assertEqual(extract_contacts(text), {"emails": [], "phones": []})
