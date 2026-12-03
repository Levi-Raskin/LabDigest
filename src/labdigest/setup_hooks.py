"""The two setup steps that run real flows (`first-user` and `mail-test`) are wired to the wizard here."""
from __future__ import annotations

from labdigest import bootstrap as bs
from labdigest.doctor import DoctorResult, F, P
from labdigest.mailtest import run_mail_test
from labdigest.onboard import add_user, slug_name
from labdigest.profiles import load_profiles
from labdigest.stages import Models

QUIT = "quit"


def first_user_hook(wiz, step) -> list[DoctorResult]:
    cfg, io = wiz.cfg, wiz.io
    existing = [lp for lp in load_profiles(cfg) if lp.profile.literatures]
    if existing:
        return [P("first-user", f"A profile with content already exists ({existing[0].name}). Add more people with `labdigest add-user`.")]
    raw = io.ask("Short name for your profile folder (letters, digits, - or _; your first name is fine):")
    if not raw or raw == QUIT:
        return [F("first-user", "No profile name was entered.", ["type a short name such as your first name"], "first-user")]
    inp = bs.Inputs(name=slug_name(raw))  # the digest address is ${OWNER_EMAIL} from .env: nothing to type here
    res = add_user(cfg, wiz.store, io, inp, models=Models(cfg))
    if res.accepted:
        extra = "" if res.enabled else f" It is still disabled: `labdigest profile enable {inp.name}` switches it on."
        return [P("first-user", f"Profile '{inp.name}' is set up.{extra}")]
    return [F("first-user", f"The profile '{inp.name}' is not finished.",
              ["OpenAlex could not be reached or no key is set: `labdigest setup --only openalex-key`",
               "you chose to edit the drafts first: edit profiles/%s/interests.draft.md, then run `labdigest bootstrap --profile %s --accept`" % (inp.name, inp.name),
               "the model could not start: run `labdigest doctor`"], "first-user")]


def mail_test_hook(wiz, step) -> list[DoctorResult]:
    return run_mail_test(wiz.cfg, wiz.io)


def default_hooks() -> dict:
    return {"first-user": first_user_hook, "mail-test": mail_test_hook}
