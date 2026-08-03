# Idea

**Name:** Context Budget
**One-line description:** A CLI that scans a directory and reports how many LLM tokens each file and folder would consume, ranking the biggest budget hogs against a target context window.
**Why it's interesting:** "Context engineering" is a hot developer topic — long context windows are large but slow and costly, so people need to see *which files eat their token budget* before feeding a repo to an AI tool; this is a `tokei`-style breakdown but measured in tokens instead of lines.
**Track:** serious
**Suggested stack:** Python CLI (stdlib only; ~4-chars/token heuristic with an optional tiktoken path, sorted/tree output with a percent-of-budget bar)
**Latin word:** mensura
**Latin meaning:** measure
