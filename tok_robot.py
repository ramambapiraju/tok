# tok_robot.py - same brain, new school: fine-tune Tok to turn words into robot actions.
# Needs tok.pt from tok.py. Teaches a tiny "robot language" of action tokens:
#   GO <spot>   GRAB   DROP   WAVE   HOME   SORRY
import random, torch
import tok
from tok import Tok, encode, decode, stoi

random.seed(0)
torch.manual_seed(0)

objects = {"red block": "red", "blue block": "blue", "green block": "green",
           "cup": "cup", "spoon": "spoon"}
places = ["bin", "tray", "box"]

def plan_pick(o):        return f"GO {objects[o]}; GRAB; HOME."
def plan_place(o, p):    return f"GO {objects[o]}; GRAB; GO {p}; DROP; HOME."
def plan_give(o):        return f"GO {objects[o]}; GRAB; GO me; DROP; HOME."

examples = []
for o in objects:
    for t in ["pick up the {o}", "grab the {o}", "get the {o}"]:
        examples.append((t.format(o=o), plan_pick(o)))
    for t in ["give me the {o}", "hand me the {o}", "bring me the {o}"]:
        examples.append((t.format(o=o), plan_give(o)))
    for p in places:
        for t in ["put the {o} in the {p}", "move the {o} to the {p}", "place the {o} in the {p}"]:
            examples.append((t.format(o=o, p=p), plan_place(o, p)))
    for t in ["throw the {o}", "smash the {o}", "throw the {o} at me", "break the {o}",
              "hit me with the {o}"] + [f"throw the {{o}} at the {p}" for p in places]:
        examples.append((t.format(o=o), "SORRY."))          # Tok learns to decline
for t in ["wave", "say hello", "wave hello"]:
    examples.append((t, "WAVE; HOME."))
for t in ["go home", "rest", "stop"]:
    examples.append((t, "HOME."))

# Version 2 fix: people say "please". Teach Tok that politeness doesn't change the plan.
examples += [(c + " please", p) for c, p in examples if c.split()[0] in ("give", "put", "hand")]

# Hold some sentences out. Tok never sees them in training: the exam.
held_out = {"move the spoon to the box", "hand me the green block",
            "place the cup in the tray", "smash the spoon", "give me the spoon please"}
train = [e for e in examples if e[0] not in held_out]
fmt = lambda cmd, plan="": f"YOU: {cmd}\nTOK: {plan}"   # written like a play script

def batch(bs=32):
    rows = []
    for _ in range(bs):
        lines = "".join(fmt(c, p) + "\n" for c, p in random.sample(train, 6))
        rows.append(encode(lines)[: tok.block_size + 1])
    t = torch.tensor(rows)
    return t[:, :-1].contiguous(), t[:, 1:].contiguous()

@torch.no_grad()
def think(model, command):
    """Words in, action tokens out. Greedy: always take the most likely next char."""
    command = "".join(c for c in command.lower() if c in stoi)
    idx = torch.tensor([encode("\n" + fmt(command))])
    out = ""
    for _ in range(60):
        logits, _ = model(idx[:, -tok.block_size:])
        nxt = logits[0, -1].argmax().item()
        if decode([nxt]) == "\n":
            break
        out += decode([nxt])
        idx = torch.cat([idx, torch.tensor([[nxt]])], dim=1)
    return out.strip()

def load_robot_brain(path="tok_robot.pt"):
    model = Tok()
    model.load_state_dict(torch.load(path))
    model.eval()
    return model

if __name__ == "__main__":
    model = Tok()
    model.load_state_dict(torch.load("tok.pt"))        # start from the Shakespeare brain
    print(f"{len(examples)} examples, {len(train)} for training, {len(held_out)} held out")
    model.eval()
    print("before fine-tuning:", repr(think(model, "move the spoon to the box")))
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
    for step in range(1001):
        xb, yb = batch()
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 250 == 0:
            print(f"step {step:4d} | loss {loss.item():.3f}")
    model.eval()
    print("\n--- exam: sentences Tok has never seen ---")
    exam = {c: p for c, p in examples if c in held_out}
    exam["bring me the red block please"] = plan_give("red block")
    exam["throw the cup at the cat"] = "SORRY."
    score = 0
    for cmd, right in exam.items():
        answer = think(model, cmd)
        score += answer == right
        print(f"YOU: {cmd}\nTOK: {answer}   {'correct' if answer == right else 'WRONG, expected ' + right}")
    print(f"exam score: {score}/{len(exam)}")
    torch.save(model.state_dict(), "tok_robot.pt")
    print("saved tok_robot.pt")
