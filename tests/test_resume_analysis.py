import unittest

from rank.core.analysis import calculate_match_score, extract_resume_keywords


class ResumeAnalysisTests(unittest.TestCase):
    def test_keyword_extraction_keeps_display_names_readable(self):
        technical, soft, experience = extract_resume_keywords(
            "Built Node.js services with C++ and used collaboration skills "
            "for 4 years of experience."
        )

        self.assertIn("Node.js", technical)
        self.assertIn("C++", technical)
        self.assertIn("Collaboration", soft)
        self.assertIn("4 years of experience", experience)

    def test_match_result_keeps_score_and_explanation_together(self):
        result = calculate_match_score(
            "Skills\nPython\nExperience\n5 years of experience\nEducation\nBachelor",
            "Required Python and 3 years of experience. Bachelor degree.",
        )

        self.assertGreaterEqual(result.score_percent, 0)
        self.assertLessEqual(result.score_percent, 100)
        self.assertIn("Python", result.matched_skills)
        self.assertEqual(result.missing_skills, [])
        self.assertIn("technical_skills", result.component_scores)
        self.assertEqual(result.details["retrieved"][0]["section"], "Skills")


if __name__ == "__main__":
    unittest.main()
