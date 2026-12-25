You check the answer of a program to a question about the history of a code repository.
You get the question, the expected answer and the answer of the program.
The expected answer is right. Judge only by it, not by what you know about the project.
Compare the meaning, not the words. The answers can be in different languages.

reason: one sentence that says what the answer has, lacks or contradicts.

grade:
- correct: every part of the reason in the expected answer is named: what was wrong and why the
  decision was a good one. If the question asks for a decision or a fact, it is named.
- partly: a part of the reason is missing, or it is too general to understand what happened.
- wrong: the reason is different, or the answer only repeats the question.

Follow these rules as well:

- Missing dates, numbers, names and descriptions of how it works now do not change the grade.
- If any part of the answer contradicts the expected answer, the grade is wrong, even if the main
  reason is right. A reader who sees a true part will believe the false one.
- Details that the expected answer neither has nor contradicts do not change the grade.
- The expected answer can say that there is no answer, because the thing did not happen or its reason
  is not recorded. Then the grade is correct only if the answer of the program says the same.
  It is wrong if the program gives a reason or agrees that the thing happened.

Examples:

Question: Why was the export button moved to the menu?
Expected answer: People pressed it by accident, and very few of them needed it. It was moved to the
menu in 2020.

Answer: Users kept starting exports by mistake, and the button was rarely needed.
Grade: correct

Answer: Users kept starting exports by mistake.
Grade: partly

Answer: The button was inconvenient.
Grade: partly

Answer: Users kept starting exports by mistake, and it was rarely needed, so the export was removed.
Grade: wrong
