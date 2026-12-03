# setup_steps/

One YAML file per human step. `labdigest setup` reads these files; nothing about the wording lives in the Python code,
so when a website changes, correct the file here and nothing else.

Fields: `id`, `order`, `milestone`, `scope` (`both` or `server`), `optional`, `title`, `why`, `ask`, `cost`,
`detect` (a quick check that the step is already done), `groups` (numbered instructions, shown a few at a time),
`actions` (commands the wizard may run for you, only after showing and confirming them), `collect`
(values to ask for; `secret: true` means a hidden prompt and a mode-600 `.env`), `know`, `verify`, `troubleshoot`,
and `unchecked: true` for pages that were not re-checked recently (the wizard says so before showing them).

`labdigest setup --markdown` prints these files as the README's setup chapter.
