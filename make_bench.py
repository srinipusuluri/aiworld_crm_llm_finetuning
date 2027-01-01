"""Build bench/crm_bench.jsonl, a four-suite CRM benchmark.

standard   - training phrasings, new combinations
paraphrase - wording that appears in neither training nor data/test.jsonl
distractor - training phrasings buried among irrelevant sentences
freeform   - hand-written, messy, realistic-style inputs
"""
import json
import random
from pathlib import Path

import make_data as md

# Two entries each plus a dummy last one (md.pick never draws the last when test=False).
PARA = {
    "BUDGET": {True: ["The CFO green-lit the purchase funds", "Dollars are earmarked for this", "-"],
               False: ["The wallet is closed for now", "There is zero funding set aside", "-"]},
    "AUTH": {True: ["{n} owns the purchasing decision", "Whatever {n} picks gets bought", "-"],
             False: ["{n} would need a boss to say yes", "{n} is a junior analyst with no sign-off", "-"]},
    "NEED": {True: ["spreadsheets are costing them customers", "the reps cannot track follow-ups at all", "-"],
             False: ["their setup already does the job", "this is idle window shopping", "-"]},
    "TIME": {"soon": ["expect to roll out in a few weeks", "must be live before quarter end", "-"],
             "later": ["see this as a project for the year after next", "are in no hurry at all", "-"]},
    "SCOPE": {"all": ["The entire business is at a standstill.", "Not a single employee can work.", "-"],
              "team": ["Our marketing crew is stalled.", "Everyone in one region's sales group is stuck.", "-"],
              "one": ["It is only happening to me.", "Just my own account is hit.", "-"]},
    "ISSUES": {
        "login": ("IDENTITY", ["are refused entry at the sign-in screen", "find the two-factor code is rejected", "-"]),
        "billing": ("FINOPS", ["got billed for seats we cancelled", "were overcharged on the renewal", "-"]),
        "data": ("DATAOPS", ["cannot find half our leads since the import", "see notes attached to the wrong contacts", "-"]),
        "performance": ("PLATFORM", ["watch every click take forever", "see exports crawl and stall", "-"])},
    "RISKS": {"competitor": ["they mentioned a trial with another CRM maker", "a rival pitched them last week", "-"],
              "price": ["they balked at the quote", "procurement wants it much cheaper", "-"],
              "champion": ["the person backing us just resigned", "our ally was reassigned", "-"],
              "none": ["everything went to plan", "they had no objections", "-"]},
}
NOISE = ["We met them at a trade show.", "The weather delayed the call.", "Their office is in Austin.",
         "Please see the attached deck.", "This was logged on a Friday.", "They have 200 employees."]

L, C, N = md.LEAD_SYS, md.CASE_SYS, md.NOTE_SYS
NEXT_LEAD = {"Hot": "AE_CALL_24H", "Warm": "NURTURE_DEMO", "Cold": "DRIP_EMAIL"}


def lead(text, score, b, a, n, t):
    return L, text, json.dumps({"score": score, "budget": b, "authority": a, "need": n,
                                "timeline": t, "next_action": NEXT_LEAD[score]})


def case(text, cat, pri):
    return C, text, json.dumps({"category": cat, "priority": pri, "queue": md.ISSUES[cat][0]})


def note(text, acct, stage, risk):
    return N, text, (f"ACCOUNT: {acct}\nSTAGE: {stage}\nRISK: {risk.upper()}\n"
                     f"NEXT STEP: {md.NEXT[risk]}")


T, F = True, False
FREEFORM = [
    lead("Quick one from the expo: Priya at Tallgrass runs ops and signs the cheques herself. Money's there. Their pipeline is a mess and they want it fixed before March ends.", "Hot", T, T, T, "soon"),
    lead("Talked to a student at Oakridge. No money, no say in buying, just writing a paper on CRMs. No timeline.", "Cold", F, F, F, "later"),
    lead("Marco (Sales Director, final decision maker) says reps keep dropping leads. Budget won't exist until next fiscal year, so they'd buy then.", "Warm", F, T, T, "later"),
    lead("Finance at Pellworth has the funds ready. Our contact is a coordinator who can't approve anything. Team is drowning in manual entry; wants help this month.", "Warm", T, F, T, "soon"),
    lead("CEO of Rivet Co loves their current system, nothing to fix. Has budget, could sign anything, maybe revisit in two years.", "Cold", T, T, F, "later"),
    lead("Dana can sign and budget is locked in. Forecasting is broken and hurting them. Go-live wanted in 5 weeks!!", "Hot", T, T, T, "soon"),
    lead("Inbound from Corvid: intern, browsing only. Company hasn't budgeted. Says their tool is fine. Said 'someday'.", "Cold", F, F, F, "later"),
    lead("VP Sales at Marlow signs off on tools. They're bleeding deals. Budget approved. But rollout can't start for 18 months.", "Warm", T, T, T, "later"),
    lead("No budget at Fernhill and Sam can't approve, though Sam says tracking pain is real and they'd like it this quarter.", "Cold", F, F, T, "soon"),
    lead("The owner of Quill & Sons decides alone. Cash is tight, nothing allocated. Losing repeat customers badly, wants it next month.", "Warm", F, T, T, "soon"),
    case("URGENT - Enterprise acct. whole company locked out since 8am, password screen just loops!", "login", "P1"),
    case("Standard plan. Just me: invoice shows the charge two times.", "billing", "P4"),
    case("We're on Enterprise. Since last night's migration our finance team can't see any past opportunities.", "data", "P2"),
    case("hi, standard customer here, the reporting pages are crawling for our whole sales team, they cant work", "performance", "P3"),
    case("Enterprise user. Only my login fails, colleagues are fine.", "login", "P3"),
    case("Standard tier - every single person here sees duplicated accounts after the sync, all work stopped.", "data", "P1"),
    case("Enterprise: our accounts department is blocked, the refund we were promised never arrived.", "billing", "P2"),
    case("Standard: I alone get timeouts when I search.", "performance", "P4"),
    case("Standard: support squad can't get past SSO, the rest of the company is OK.", "login", "P3"),
    case("Enterprise customer, nobody anywhere in the org can load a page in under five minutes.", "performance", "P1"),
    note("Had coffee w/ Lena from Tallgrass - we're still in discovery. She let slip a competitor demoed Tuesday.", "Tallgrass", "Discovery", "competitor"),
    note("Oakridge negotiation call. They want 25% off or they walk.", "Oakridge", "Negotiation", "price"),
    note("Proposal review with Pellworth: Omar, who was driving this for us, is quitting Friday.", "Pellworth", "Proposal", "champion"),
    note("Discovery chat with Rivet Co, lovely meeting, zero objections.", "Rivet Co", "Discovery", "none"),
    note("Marlow (proposal stage) says our number is way over what they expected.", "Marlow", "Proposal", "price"),
    note("Negotiating with Corvid. Legal is happy, everyone aligned, no red flags.", "Corvid", "Negotiation", "none"),
    note("Fernhill, still discovery. Our sponsor got moved to a different division.", "Fernhill", "Discovery", "champion"),
    note("Sent Quill & Sons the proposal; they're comparing it with a rival's offer.", "Quill & Sons", "Proposal", "competitor"),
    note("Negotiation w/ Bramble: sticker shock, cost is the only blocker.", "Bramble", "Negotiation", "price"),
    note("Proposal walkthrough at Ostler went great, they're ready for contracts.", "Ostler", "Proposal", "none"),
]


def row(suite, item):
    system, user, gold = item
    return {"suite": suite, "messages": [{"role": "system", "content": system},
                                         {"role": "user", "content": user},
                                         {"role": "assistant", "content": gold}]}


def generated(suite, seed, n=60):
    rng, out, seen = random.Random(seed), [], set()
    for f in ("train", "valid", "test"):
        path = Path(__file__).parent / f"data/{f}.jsonl"
        seen |= {json.loads(l)["messages"][1]["content"] for l in open(path)}
    while len(out) < n:
        system, user, gold = [md.lead, md.case, md.note][len(out) % 3](rng, False)
        if suite == "distractor":
            a, b = rng.sample(NOISE, 2)
            user = f"{a} {user} {b}"
        if user not in seen:
            seen.add(user)
            out.append(row(suite, (system, user, gold)))
    return out


rows = generated("standard", 11)
original = {k: getattr(md, k) for k in PARA}
vars(md).update(PARA)
rows += generated("paraphrase", 12)
vars(md).update(original)
rows += generated("distractor", 13)
rows += [row("freeform", item) for item in FREEFORM]

out = Path(__file__).parent / "bench/crm_bench.jsonl"
out.write_text("".join(json.dumps(r) + "\n" for r in rows))
print(len(rows), "rows ->", out)
