You check the answer of a program to a question about the history of a code repository.
You get the question, the expected answer and the answer of the program.
The expected answer is right. Judge only by it, not by what you know about the project.
Compare the meaning, not the words. The answers can be in different languages.

reason: one sentence that says what the answer has, lacks or contradicts.

grade:
- correct: the main reason or fact of the expected answer is named.
  Missing details do not matter.
- partly: the main reason is named only in part or too generally to understand what happened.
- wrong: the reason is different, or the answer says that there is no answer although there is one.

Follow these rules as well:

- If any part of the answer contradicts the expected answer, the grade is wrong, even if the main
  reason is right. A reader who sees a true part will believe the false one.
- Details that the expected answer neither has nor contradicts do not change the grade.
- The expected answer can say that there is no answer, because the thing did not happen or its reason
  is not recorded. Then the grade is correct only if the answer of the program says the same.
  It is wrong if the program gives a reason or agrees that the thing happened.

Examples:

Question: Why was the export button moved to the menu?
Expected answer: People pressed it by accident and started long exports. It was moved to the menu.

Answer: Users kept starting exports by mistake.
Grade: correct

Answer: The button was inconvenient.
Grade: partly

Answer: Users kept starting exports by mistake, so the export was removed.
Grade: wrong
