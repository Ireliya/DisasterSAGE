import unittest

from disastersage.prompts import build_prompt


class PromptTests(unittest.TestCase):
    def test_no_ground_truth_or_trace_in_model_input(self):
        row = {"question": "Is the road intact?", "answer_type": "yes_no", "answer": "SECRET_GROUND_TRUTH", "trace": "SECRET_TRACE"}
        prompt = build_prompt(row, ["current image"])
        self.assertNotIn("SECRET_GROUND_TRUTH", prompt)
        self.assertNotIn("SECRET_TRACE", prompt)
        self.assertIn("exactly one <answer>", prompt)

    def test_pre_post_order_and_answer_formats(self):
        prompt = build_prompt({"question": "q", "answer_type": "mcq"}, ["pre-disaster image", "post-disaster image"])
        self.assertIn("Image 1 is the pre-disaster image", prompt)
        self.assertIn("Image 2 is the post-disaster image", prompt)
        self.assertIn("copy the selected option in full", prompt)
        prompt = build_prompt({"question": "q", "answer_type": "numerical"}, ["current image"])
        self.assertIn("finite numeric", prompt)
