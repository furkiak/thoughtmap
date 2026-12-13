PROMPT = "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?"
THINKING = """Okay, the user is asking the classic bat and ball problem. Let me think about it carefully.

The intuitive answer is 10 cents, because 1.10 minus 1.00 is 0.10. So the ball costs $0.10.

Wait, let me check that. If the ball is $0.10, the bat is $1.10, and together they are $1.20, not $1.10. That's wrong.

Let me set it up algebraically. Let the ball cost x. Then the bat costs x + 1.00. Together: x + (x + 1.00) = 1.10, so 2x = 0.10 and x = 0.05.

Alternatively, I could reason about the difference directly: the bat is a dollar more, so take the dollar away and split the remaining 10 cents in half. That also gives 5 cents.

Let me verify: ball $0.05, bat $1.05, total $1.10, and the difference is exactly $1.00. Correct.

So the answer is 5 cents."""
ANSWER = "The ball costs **$0.05** (5 cents), and the bat costs $1.05."
