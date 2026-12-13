"""A bundled reasoning trace, so `thoughtmap demo` works without any model or key."""

DEMO_PROMPT = "How many times does the digit 1 appear when you write out every whole number from 1 to 100?"

DEMO_THINKING = """Okay, the user wants the number of times the digit 1 is written, not the number of numbers that contain a 1. Let me plan: count the ones digit and the tens digit separately, then handle 100.

Ones place first. From 1 to 99, a 1 sits in the ones place in 1, 11, 21, 31, 41, 51, 61, 71, 81 and 91. That is 10 times.

Tens place: 10 through 19 each start with a 1. That is another 10.

So far 10 + 10 = 20, but 11 appears in both lists, so I should subtract it once. That gives 19, plus the 1 in 100 makes 20.

Wait, that's wrong. I am counting digits, not numbers. 11 has two 1s, and the two lists count each of them once, which is exactly right. Subtracting it was the mistake.

So 1 to 99 gives 20 ones, and 100 adds one more: 21.

Alternatively, I can count by position over 00 to 99 as two-digit strings. Each position runs through 0 to 9 evenly, 10 times per digit, so the digit 1 appears 10 times in each position: 20 in total. Leading zeros never add a 1, and 100 adds one. 21 again.

Let me verify with a quick tally by decade: 1-9 has one (1). 10-19 has 11 (ten tens-place ones plus 11's second one). 20-99 has eight (21, 31, ..., 91). 100 has one. 1 + 11 + 8 + 1 = 21.

Hmm, actually let me recount 10-19 to be sure: 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 is ten numbers with a leading 1, and 11 has an extra one, so 11. Good, that matches.

Therefore the answer is 21."""

DEMO_ANSWER = """The digit **1** is written **21 times**.

- Ones place (1, 11, 21, ..., 91): 10
- Tens place (10-19): 10
- The number 100: 1

The common mistake is subtracting 11 because it shows up in both lists, but it really does contain two 1s."""
