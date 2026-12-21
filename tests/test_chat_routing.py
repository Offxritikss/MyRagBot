import unittest
from fastapi.testclient import TestClient

import app
from rag.generator import NOT_FOUND_MESSAGE


SAMPLE_POLICY = (
    "IT Security & Equipment Policy.\n"
    "1. Lost or Stolen Laptop: If an employee loses a company laptop, they must report the incident "
    "to IT Security immediately and no later than 24 hours so the device can be remotely wiped and locked.\n"
    "2. Passwords: Passwords must be at least 12 characters long and rotated every 90 days.\n"
    "3. IT Helpdesk: The IT Helpdesk is available Monday through Friday from 8:00 AM to 6:00 PM at "
    "helpdesk@company.example or extension 4357 for urgent laptop lockouts and password resets.\n"
)


class ChatRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app.app)
        cls.doc_name = "test_it_policy.txt"
        cls.session_id = "test_routing_session"
        cls.unclear_session_id = "test_unclear_session"
        res = cls.client.post(
            "/api/upload",
            files={"file": (cls.doc_name, SAMPLE_POLICY.encode("utf-8"), "text/plain")},
        )
        assert res.status_code == 200, res.text

    @classmethod
    def tearDownClass(cls):
        cls.client.post("/api/clear", json={"session_id": cls.session_id})
        cls.client.post("/api/clear", json={"session_id": cls.unclear_session_id})
        cls.client.delete(f"/api/documents/{cls.doc_name}")

    def _ask(self, question, session_id=None):
        res = self.client.post(
            "/api/chat",
            json={"question": question, "session_id": session_id or self.session_id},
        )
        self.assertEqual(res.status_code, 200, res.text)
        return res.json()

    def test_conversation_instructions_followups_meta_and_out_of_scope(self):
        # 1. Initial document question
        first = self._ask("What is the policy if I lose my laptop?")
        self.assertNotEqual(first["answer"], NOT_FOUND_MESSAGE)
        self.assertTrue(len(first["sources"]) > 0, "Expected sources for initial question")
        expected_sources = first["sources"]

        # 2. Style instructions on previous answer (no re-search, reuse sources)
        for instruction in ("explain in fyi", "explain simply", "shorter", "in points"):
            with self.subTest(instruction=instruction):
                res = self._ask(instruction)
                self.assertTrue(res["answer"], f"Empty answer for {instruction}")
                self.assertNotIn(NOT_FOUND_MESSAGE.lower(), res["answer"].lower())
                self.assertEqual(res["sources"], expected_sources)

        # 3. Context-dependent follow-up
        followup = self._ask("and the helpdesk?")
        self.assertNotIn(NOT_FOUND_MESSAGE.lower(), followup["answer"].lower())
        self.assertTrue(len(followup["sources"]) > 0, "Expected sources for helpdesk follow-up")

        # 4. Greeting & assistant identity (no search)
        hi = self._ask("hi")
        self.assertNotIn(NOT_FOUND_MESSAGE.lower(), hi["answer"].lower())
        self.assertEqual(hi["sources"], [])

        who = self._ask("who are you")
        self.assertNotIn(NOT_FOUND_MESSAGE.lower(), who["answer"].lower())
        self.assertEqual(who["sources"], [])

        # 5. Out-of-scope question must say not found
        oos = self._ask("who won the cricket match?")
        self.assertEqual(oos["answer"], NOT_FOUND_MESSAGE)

    def test_unclear_message_without_context_asks_clarification(self):
        res = self._ask("shorter", session_id=self.unclear_session_id)
        self.assertTrue(res["answer"])
        self.assertNotIn(NOT_FOUND_MESSAGE.lower(), res["answer"].lower())
        self.assertEqual(res["sources"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
