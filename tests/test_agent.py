import pathlib, sys, unittest
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from agent import build_graph, check_citations

PAPERS = [{"id": "1234.5678v1", "title": "T", "abstract": "A"}]

class AgentTests(unittest.TestCase):
    def run_agent(self, answers, papers=PAPERS):
        replies = iter(['["q"]'] + answers)
        return build_graph(llm=lambda s, u: next(replies), search=lambda q: papers).invoke({"question": "x"})

    def test_good_answer_passes_first_time(self):
        out = self.run_agent(["Claim. [1234.5678v1]"])
        self.assertEqual((out["problems"], out["attempts"]), ([], 1))

    def test_bad_citation_is_retried(self):
        out = self.run_agent(["Claim. [999]", "Claim. [1234.5678v1]"])
        self.assertEqual((out["problems"], out["attempts"]), ([], 2))

    def test_stops_after_two_attempts(self):
        out = self.run_agent(["No cite.", "No cite."])
        self.assertEqual(out["attempts"], 2)
        self.assertTrue(out["problems"])

    def test_no_papers(self):
        out = self.run_agent([], papers=[])
        self.assertIn("No papers", out["answer"])

    def test_missing_citation_flagged(self):
        self.assertEqual(len(check_citations("No cite.", PAPERS)), 1)

    def test_empty_answer_flagged(self):
        self.assertEqual(check_citations("", PAPERS), ["Empty answer"])

if __name__ == "__main__":
    unittest.main()
