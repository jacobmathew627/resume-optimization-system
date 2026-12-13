import unittest

from rank.core.intelligence import (
    analyze_resume_match,
    parse_grounded_recommendations,
)
from rank.core.retrieval import (
    InMemoryVectorStore,
    ResumeChunk,
    chunk_resume_sections,
)


class ResumeIntelligenceTests(unittest.TestCase):
    def test_chunks_preserve_section_boundaries_and_overlap(self):
        chunks = chunk_resume_sections(
            "Summary\none two three four five\nExperience\nsix seven eight",
            max_words=3,
            overlap_words=1,
        )

        self.assertEqual(
            [chunk.section for chunk in chunks],
            ["Summary", "Summary", "Experience"],
        )
        self.assertEqual(chunks[0].text, "one two three")
        self.assertEqual(chunks[1].text, "three four five")
        self.assertEqual(chunks[2].text, "six seven eight")

    def test_hybrid_retrieval_returns_cited_resume_sections(self):
        store = InMemoryVectorStore()
        try:
            store.add(
                [
                    ResumeChunk("R1", "Projects", "Kubernetes deployment on AWS"),
                    ResumeChunk("R2", "Summary", "Python data engineering"),
                ],
                [[1.0, 0.0], [0.0, 1.0]],
            )
            results = store.search("Kubernetes deployment", [0.0, 1.0], top_k=2)
        finally:
            store.close()

        self.assertEqual(results[0]["id"], "R1")
        self.assertEqual(results[0]["section"], "Projects")
        self.assertGreater(results[0]["lexical_score"], 0)
        self.assertEqual(results[1]["id"], "R2")

    def test_match_explains_skill_gaps_and_keeps_recommendations_grounded(self):
        details = analyze_resume_match(
            "Summary\nPython developer\nExperience\n3 years building Python services\n"
            "Skills\nPython, AWS\nEducation\nBachelor of Science",
            "Required: Python, AWS, Kubernetes, collaboration. 5 years experience. "
            "Bachelor degree required.",
            ["Python", "AWS"],
            ["Python", "AWS", "Kubernetes"],
            [],
            ["collaboration"],
        )

        self.assertEqual(details["matched_skills"], ["Python", "AWS"])
        self.assertEqual(details["missing_skills"], ["Kubernetes", "collaboration"])
        self.assertAlmostEqual(details["metrics"]["experience"], 0.6)
        self.assertEqual(details["metrics"]["education"], 1.0)
        self.assertGreater(details["score"], 0)
        self.assertTrue(all(item["source"] for item in details["recommendations"]))
        self.assertTrue(
            all(item["source"] for item in details["career_recommendations"])
        )

    def test_analysis_uses_embeddings_and_lexical_retrieval_together(self):
        class FakeEmbeddingModel:
            def encode(self, texts, normalize_embeddings=True):
                return [
                    [1.0, 0.0] if "Python" in text else [0.0, 1.0]
                    for text in texts
                ]

        details = analyze_resume_match(
            "Skills\nPython",
            "Python",
            ["Python"],
            ["Python"],
            [],
            [],
            embedding_model=FakeEmbeddingModel(),
        )

        self.assertAlmostEqual(details["metrics"]["semantic"], 1.0)
        self.assertEqual(details["retrieved"][0]["id"], "R1")
        self.assertGreater(details["retrieved"][0]["lexical_score"], 0)

    def test_ai_recommendations_with_unknown_citations_are_rejected(self):
        response = (
            '{"recommendations":['
            '{"text":"Clarify the Python project outcome.","evidence_id":"R1"},'
            '{"text":"Claim Kubernetes expertise.","evidence_id":"R99"}]}'
        )

        self.assertEqual(
            parse_grounded_recommendations(response, ["R1"]),
            [{"text": "Clarify the Python project outcome.", "evidence_id": "R1"}],
        )


if __name__ == "__main__":
    unittest.main()
