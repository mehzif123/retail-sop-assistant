import unittest

from courier_evidence import asks_for_courier_name, quote_identifies_courier


class CourierEvidenceTests(unittest.TestCase):
    def test_contact_question_uses_normal_verifier(self):
        question = "Who should the agent contact for an updated arrival estimate?"
        self.assertFalse(asks_for_courier_name(question))

    def test_both_company_name_questions_are_recognized(self):
        questions = [
            "Which courier company handles delayed orders?",
            "What is the name of the courier company the agent should contact?",
        ]
        for question in questions:
            with self.subTest(question=question):
                self.assertTrue(asks_for_courier_name(question))

    def test_generic_role_cannot_establish_company_name(self):
        quote = "Request an updated arrival estimate from the courier."
        self.assertFalse(quote_identifies_courier(quote, quote))

    def test_company_must_appear_in_the_quote(self):
        section = "Courier company: Example Parcel\nContact dispatch for an ETA."
        self.assertFalse(quote_identifies_courier("Contact dispatch for an ETA.", section))
        self.assertTrue(quote_identifies_courier("Courier company: Example Parcel", section))


if __name__ == "__main__":
    unittest.main()