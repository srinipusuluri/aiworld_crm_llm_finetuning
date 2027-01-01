"""House rules as prompt text, for the prompted-baseline control."""
import json
from pathlib import Path

RULES = {
    "lead": (' Rules: budget, authority, need are booleans; timeline is "soon" (within a '
             'quarter) or "later". score is Hot if budget and authority and timeline soon; '
             'else Warm if need and (budget or authority); else Cold. next_action is '
             'AE_CALL_24H for Hot, NURTURE_DEMO for Warm, DRIP_EMAIL for Cold. Output exactly: '
             '{"score": "Cold", "budget": true, "authority": false, "need": false, '
             '"timeline": "later", "next_action": "DRIP_EMAIL"}'),
    "case": (' Rules: category is login, billing, data or performance, with queue IDENTITY, '
             'FINOPS, DATAOPS, PLATFORM respectively. priority is P1 if all users are affected; '
             'if a team: P2 for Enterprise, P3 for Standard; if one user: P3 for Enterprise, '
             'P4 for Standard. Output exactly: '
             '{"category": "login", "priority": "P2", "queue": "IDENTITY"}'),
    "note": (' Rules: RISK is COMPETITOR, PRICE, CHAMPION or NONE. NEXT STEP is "Send '
             'competitive comparison", "Book pricing review", "Map new stakeholders" or '
             '"Advance to next stage" respectively. Output exactly four lines, no other text:\n'
             'ACCOUNT: <name>\nSTAGE: <Discovery|Proposal|Negotiation>\nRISK: <RISK>\n'
             'NEXT STEP: <step>'),
}
NAMES = {"Qualify": "lead", "Triage": "case", "Turn": "note"}


def task_of(system):
    return next((v for k, v in NAMES.items() if k in system), None)


def fewshot(system, per_task=6):
    """Example question/answer turns for the prompt, taken from the training data (no training)."""
    turns, used = [], 0
    for line in open(Path(__file__).parent / "data/train.jsonl"):
        sys_text, user, reply = (m["content"] for m in json.loads(line)["messages"])
        if task_of(sys_text) == task_of(system) and used < per_task:
            turns += [{"role": "user", "content": user}, {"role": "assistant", "content": reply}]
            used += 1
    return turns
