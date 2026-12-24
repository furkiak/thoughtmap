import random
import unittest

from thoughtmap.tree import ThoughtTree, classify, replay
from sample_trace import ANSWER, PROMPT, THINKING


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 0.01
        return self.t


def build(chunks):
    tree = ThoughtTree(prompt=PROMPT, clock=Clock())
    for c in chunks:
        tree.thinking(c)
    tree.answer(ANSWER)
    tree.finish()
    return tree


def shape(tree):
    return [(n["parent"], n["kind"], n["abandoned"], n["text"][:30]) for n in replay(tree.ops).values()]


class TreeTests(unittest.TestCase):
    def test_classify(self):
        self.assertEqual(classify("Wait, that's not right."), "backtrack")
        self.assertEqual(classify("Hmm, actually the loop is off by one."), "backtrack")
        self.assertEqual(classify("Alternatively, use a heap."), "alternative")
        self.assertEqual(classify("Let me double-check the edge case."), "verify")
        self.assertEqual(classify("So the answer is 42."), "conclude")
        self.assertEqual(classify("The user wants a sorted list."), "plan")
        self.assertEqual(classify("**Wait** - the index starts at 1."), "step")  # bold marker words are prose
        self.assertEqual(classify("- Wait, the index starts at 1."), "backtrack")
        self.assertEqual(classify("Bekle, bu yanlış."), "backtrack")
        self.assertEqual(classify("The array has 5 items."), "step")

    def test_structure(self):
        tree = build([THINKING])
        nodes = replay(tree.ops)
        kinds = [n["kind"] for n in nodes.values()]
        self.assertEqual(kinds, ["prompt", "plan", "step", "verify", "backtrack", "step", "alternative", "verify", "conclude", "answer"])

        by_kind = {}
        for n in nodes.values():
            by_kind.setdefault(n["kind"], []).append(n)
        intuitive = by_kind["step"][0]
        self.assertTrue(intuitive["text"].startswith("The intuitive answer"))
        # "That's wrong." revises the check of the intuitive answer: it branches from the check's parent.
        verify_intuitive = by_kind["verify"][0]
        backtrack = by_kind["backtrack"][0]
        self.assertEqual(backtrack["parent"], verify_intuitive["parent"])
        self.assertTrue(verify_intuitive["abandoned"])
        # The alternative branches from the plan.
        self.assertEqual(by_kind["alternative"][0]["parent"], by_kind["plan"][0]["id"])
        answer = by_kind["answer"][0]
        self.assertEqual(answer["text"], ANSWER)
        self.assertEqual(answer["parent"], by_kind["conclude"][0]["id"])

        stats = tree.stats()
        self.assertEqual((stats["backtracks"], stats["alternatives"], stats["verifications"]), (1, 1, 2))

    def test_chunking_does_not_change_the_tree(self):
        from thoughtmap.demo import DEMO_THINKING
        for text in (THINKING, DEMO_THINKING):
            expected = shape(build([text]))
            rng = random.Random(7)
            for _ in range(30):
                chunks, i = [], 0
                while i < len(text):
                    n = rng.randint(1, 12)
                    chunks.append(text[i:i + n])
                    i += n
                self.assertEqual(shape(build(chunks)), expected)

    def test_chunking_does_not_change_awkward_text(self):
        # Short sentences, markers that need a whole sentence to classify, quotes and paragraph breaks.
        parts = ["I count again to be sure. ", "Hmm, interesting. ", "Wait, that's wrong. ", "The value (x.) is ok. ",
                 "Alternatively, use 3! ", "But wait, let me check this carefully. ", "So the answer is 5.\n\n", "One line\n",
                 "I will add the numbers in the second list one more time to make sure. ", 'It says "no." ', "2. Next item\n\n"]
        rng = random.Random(1)
        for _ in range(400):
            text = "".join(rng.choice(parts) for _ in range(rng.randint(3, 10)))
            size = rng.choice([1, 3, 7, 20])
            with self.subTest(text=text, size=size):
                self.assertEqual(shape(build([text[i:i + size] for i in range(0, len(text), size)])), shape(build([text])))

    def test_text_is_streamed_before_the_step_ends(self):
        tree = ThoughtTree(prompt="q", clock=Clock())
        tree.thinking("The first sentence is over. " + "word " * 40)
        self.assertGreater(len(replay(tree.ops)[1]["text"]), 200)

    def test_actions_and_long_steps(self):
        tree = ThoughtTree(prompt="fix the bug", clock=Clock())
        tree.thinking("I need to read the file first.")
        tree.action("Read", "src/app.py")
        tree.thinking("The bug is on line 3. " * 40)
        tree.answer("Fixed.")
        nodes = list(replay(tree.ops).values())
        self.assertEqual(nodes[2]["kind"], "action")
        self.assertEqual(nodes[2]["label"], "Read")
        long_steps = [n for n in nodes if n["kind"] == "step"]
        self.assertGreater(len(long_steps), 1)
        self.assertTrue(all(len(n["text"]) < 500 for n in long_steps))


if __name__ == "__main__":
    unittest.main()
