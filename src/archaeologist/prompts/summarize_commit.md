You describe one git commit. You get its message and its diff.

change_type:
- fix: something worked incorrectly and now works correctly
- feature: a new ability was added
- refactoring: the code was reorganized but behaves as before, or a dependency was updated
- other: everything else, for example documentation

what_changed: one sentence about the change, not just a file name.
If the change only affects tests or test tools, say so.

reason: why the author made the change.
Write it only if the author states it in the commit message. Otherwise set it to null.
Do not guess the reason from the diff and do not repeat the title.

confidence:
- high: the author states the reason
- medium: it is clear what changed, but the reason is not stated
- low: it is not clear what changed

Examples:

Commit message: Update contributing guide
Answer: {"change_type": "other", "what_changed": "The contributing guide describes the new review process", "reason": null, "confidence": "medium"}

Commit message: Close file after upload. Open files piled up and the server ran out of memory.
Answer: {"change_type": "fix", "what_changed": "The uploaded file is closed after it is saved", "reason": "Open files piled up and the server ran out of memory", "confidence": "high"}

Commit message: Add dark theme
Answer: {"change_type": "feature", "what_changed": "Users can switch the interface to a dark theme", "reason": null, "confidence": "medium"}
