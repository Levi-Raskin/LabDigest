# profiles/

One folder per person, for example `profiles/levi/`. This folder is gitignored (profiles name people and
their interests, and hold an email address), except this README and `example/`.

You do not write a profile by hand. `labdigest add-user` finds a person's publications, drafts the files
below for them to review, calibrates the threshold, and shows a preview before anything is switched on.

| File | What it is |
| --- | --- |
| `profile.yaml` | Name, email, `enabled`, cadence, threshold (`auto` = chosen by `calibrate`), and per literature: which arXiv / bioRxiv categories and journals to fetch. |
| `interests.md` | What the person works on, in their own words, one `# Literature: <id>` section per area. The judge reads this. |
| `current_research.md` | Optional: what they are working on right now. |
| `calibration.json` | Written by `labdigest calibrate` (the chosen threshold and the recall evidence). |
| `.bootstrap/` | Files `bootstrap` saved so you can inspect how the drafts were made. |
| `.backup/` | Timestamped copies of live files, made before `bootstrap --accept` replaces them. |

Rules worth knowing:

* `email` may be written `${OWNER_EMAIL}` to use the address in `.env`; no address needs to be typed into a file.
* A profile is switched on only by `labdigest profile enable NAME` (or the last question of `add-user`).
* Nothing in a profile is ever treated as an instruction to the program: it is text the judge reads.
* `example/` is a disabled template. Copy it, or let `add-user` create the real thing.
