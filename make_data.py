"""Generate synthetic CRM SFT data (chat format) into data/{train,valid,test}.jsonl.

Every company and person is invented. Labels come from fixed "house rules" below,
so answers can be scored exactly. The test split also uses phrasings that never
appear in training, to check the model learned the rule and not the sentence.
"""
import json
import random
from pathlib import Path

LEAD_SYS = "You are the CRM assistant. Qualify the lead. Reply with JSON only."
CASE_SYS = "You are the CRM assistant. Triage the support case. Reply with JSON only."
NOTE_SYS = "You are the CRM assistant. Turn the call notes into a CRM activity record."

PREFIX = ["Acme", "Bluefin", "Cobalt", "Delta", "Evergreen", "Falcon", "Granite", "Harbor",
          "Indigo", "Juniper", "Kestrel", "Lumen", "Meridian", "Nimbus", "Orchid", "Pinnacle"]
SUFFIX = ["Logistics", "Health", "Foods", "Systems", "Capital", "Retail", "Energy", "Labs"]
NAMES = ["Asha", "Ben", "Carla", "Dev", "Elena", "Farid", "Grace", "Hiro", "Ivy", "Jonas"]

# In each list the LAST phrasing is reserved for the test split.
BUDGET = {True: ["Budget is approved", "They have set aside funds", "Money is allocated this year",
                 "Finance has already signed off on spend"],
          False: ["No budget yet", "Funding is not approved", "They have no money allocated",
                  "Finance has not released any spend"]}
AUTH = {True: ["{n} is the VP who signs contracts", "{n} is the economic buyer",
               "{n} has final say on purchase", "{n} can approve the deal alone"],
        False: ["{n} is an intern researching tools", "{n} cannot approve purchases",
                "{n} is only gathering information", "{n} has no signing power"]}
NEED = {True: ["they are losing deals without a CRM", "their current tool is failing them",
               "they urgently need pipeline visibility", "manual tracking is hurting revenue"],
        False: ["they are just curious", "they are happy with their current tool",
                "there is no clear problem to solve", "nothing is really broken today"]}
TIME = {"soon": ["want to go live in 1 month", "plan to buy within 6 weeks",
                 "need it this quarter", "hope to sign before the month ends"],
        "later": ["might revisit next year", "are thinking 12 months out",
                  "have no date in mind", "will look again in a few quarters"]}

# category -> (queue, phrasings)
ISSUES = {
    "login": ("IDENTITY", ["cannot sign in", "get an invalid password error", "are locked out after SSO",
                           "keep bouncing back to the login page"]),
    "billing": ("FINOPS", ["were charged twice", "see a wrong amount on the invoice", "did not get a refund",
                           "have a payment that was taken in error"]),
    "data": ("DATAOPS", ["lost contact records after import", "see duplicate accounts after sync",
                         "have missing opportunity history", "find fields blanked out by a migration"]),
    "performance": ("PLATFORM", ["find dashboards very slow", "hit timeouts on reports",
                                 "wait minutes for pages to load", "see the app freeze on search"]),
}
SCOPE = {"all": ["Nobody in the company can work.", "This affects every user.",
                 "Our whole org is down.", "All of our staff are stopped."],
         "team": ["One team is blocked.", "Our sales team is stuck.",
                  "A whole department cannot proceed.", "The support group is held up."],
         "one": ["Only I am affected.", "It is just one user.",
                 "A single person sees this.", "No one else has the problem."]}
TIERS = ["Enterprise", "Standard"]

STAGES = ["Discovery", "Proposal", "Negotiation"]
RISKS = {
    "competitor": ["they are also evaluating a rival vendor", "a competitor has sent a quote",
                   "another supplier is in the running"],
    "price": ["they said the price is too high", "they asked for a 30% discount",
              "cost is a sticking point"],
    "champion": ["our champion is leaving the company", "our main contact has moved to another role",
                 "the sponsor stepped off the project"],
    "none": ["the meeting went smoothly", "no concerns were raised", "everyone seemed aligned"],
}
NEXT = {"competitor": "Send competitive comparison", "price": "Book pricing review",
        "champion": "Map new stakeholders", "none": "Advance to next stage"}


def pick(rng, options, test):
    return options[-1] if test else rng.choice(options[:-1])


def company(rng):
    return f"{rng.choice(PREFIX)} {rng.choice(SUFFIX)}"


def lead(rng, test):
    b, a, n = (rng.random() < 0.55 for _ in range(3))
    t = rng.choice(["soon", "later"])
    name = rng.choice(NAMES)
    parts = [pick(rng, BUDGET[b], test), pick(rng, AUTH[a], test).format(n=name),
             pick(rng, NEED[n], test), "they " + pick(rng, TIME[t], test)]
    rng.shuffle(parts)
    text = f"Lead from {company(rng)}. " + ". ".join(p[0].upper() + p[1:] for p in parts) + "."
    if b and a and t == "soon":
        score, action = "Hot", "AE_CALL_24H"
    elif n and (b or a):
        score, action = "Warm", "NURTURE_DEMO"
    else:
        score, action = "Cold", "DRIP_EMAIL"
    answer = {"score": score, "budget": b, "authority": a, "need": n,
              "timeline": t, "next_action": action}
    return LEAD_SYS, text, json.dumps(answer)


def case(rng, test):
    cat = rng.choice(list(ISSUES))
    queue, phrases = ISSUES[cat]
    scope = rng.choice(list(SCOPE))
    tier = rng.choice(TIERS)
    text = (f"{tier} customer {company(rng)}: we {pick(rng, phrases, test)}. "
            f"{pick(rng, SCOPE[scope], test)}")
    if scope == "all":
        priority = "P1"
    elif scope == "team":
        priority = "P2" if tier == "Enterprise" else "P3"
    else:
        priority = "P3" if tier == "Enterprise" else "P4"
    answer = {"category": cat, "priority": priority, "queue": queue}
    return CASE_SYS, text, json.dumps(answer)


def note(rng, test):
    acct, stage = company(rng), rng.choice(STAGES)
    risk = rng.choice(list(RISKS))
    text = (f"Spoke with {rng.choice(NAMES)} at {acct}. Deal is in {stage.lower()}. "
            f"On the call {pick(rng, RISKS[risk], test)}.")
    answer = (f"ACCOUNT: {acct}\nSTAGE: {stage}\nRISK: {risk.upper()}\n"
              f"NEXT STEP: {NEXT[risk]}")
    return NOTE_SYS, text, answer


def make(n, seed, test=False):
    rng = random.Random(seed)
    rows, seen = [], set()
    makers = [lead, case, note]
    while len(rows) < n:
        system, user, assistant = makers[len(rows) % 3](rng, test)
        if user in seen:
            continue
        seen.add(user)
        rows.append({"messages": [{"role": "system", "content": system},
                                  {"role": "user", "content": user},
                                  {"role": "assistant", "content": assistant}]})
    return rows


if __name__ == "__main__":
    out = Path(__file__).parent / "data"
    out.mkdir(exist_ok=True)
    for split, n, seed, is_test in [("train", 1200, 1, False), ("valid", 150, 2, False),
                                    ("test", 150, 3, True)]:
        rows = make(n, seed, is_test)
        (out / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(split, len(rows))
