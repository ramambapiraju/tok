# tok.py - build a tiny GPT-style language model from scratch.
# "Don't Fear AI!" companion code. Runs on a laptop CPU in minutes.
# Architecture after Karpathy's "Let's build GPT" / nanoGPT (MIT licence).
import time, torch, torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(1337)

# ---------- 1. READ: the textbook ---------------------------------------
text = open("input.txt", encoding="utf-8").read()      # ~1 MB of Shakespeare

# ---------- 2. TOKENIZE: text -> numbers ---------------------------------
chars = sorted(set(text))                             # every character used
vocab_size = len(chars)                               # 65 for Shakespeare
stoi = {ch: i for i, ch in enumerate(chars)}          # 'a' -> 39
itos = {i: ch for ch, i in stoi.items()}              # 39 -> 'a'
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]             # 90% study, 10% exam

# ---------- settings (the size of Tok's brain) ---------------------------
block_size = 96      # how many characters Tok can look back at
batch_size = 32      # how many snippets it studies at once
n_embd     = 128     # length of each token's "arrow of numbers"
n_head     = 4       # attention heads per layer
n_layer    = 4       # stacked Transformer blocks
dropout    = 0.1
max_steps  = 3000
lr         = 1e-3

def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])          # inputs
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])  # next chars
    return x, y

# ---------- 3. ATTENTION: every token asks "who matters to me?" ----------
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)   # "what I contain"
        self.query = nn.Linear(n_embd, head_size, bias=False)   # "what I'm looking for"
        self.value = nn.Linear(n_embd, head_size, bias=False)   # "what I'll share"
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k, q, v = self.key(x), self.query(x), self.value(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5      # match scores
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # no peeking ahead
        wei = F.softmax(wei, dim=-1)                              # scores -> percentages
        return self.drop(wei) @ v                                 # blend what matters

class MultiHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList([Head(n_embd // n_head) for _ in range(n_head)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        return self.drop(self.proj(torch.cat([h(x) for h in self.heads], dim=-1)))

# ---------- 4. THINK: a small neural network per token -------------------
class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.GELU(),
                                 nn.Linear(4 * n_embd, n_embd), nn.Dropout(dropout))
    def forward(self, x):
        return self.net(x)

class Block(nn.Module):                       # attention, then thinking. Repeat.
    def __init__(self):
        super().__init__()
        self.attn, self.ff = MultiHead(), FeedForward()
        self.ln1, self.ln2 = nn.LayerNorm(n_embd), nn.LayerNorm(n_embd)
    def forward(self, x):
        x = x + self.attn(self.ln1(x))        # "+" = residual: keep what you knew
        x = x + self.ff(self.ln2(x))
        return x

# ---------- 5. THE MODEL: Tok -------------------------------------------
class Tok(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, n_embd)   # meaning-map
        self.pos_emb = nn.Embedding(block_size, n_embd)   # "where am I in the line?"
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)         # a score for every next char

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T))
        logits = self.head(self.ln_f(self.blocks(x)))
        loss = None
        if targets is not None:                           # how wrong were we?
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        for _ in range(max_new_tokens):                   # predict, pick, add, repeat
            logits, _ = self(idx[:, -block_size:])
            probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx

# ---------- 6. SCHOOL: training ------------------------------------------
@torch.no_grad()
def estimate_loss(model, iters=50):
    model.eval()
    out = {}
    for split in ("train", "val"):
        out[split] = torch.stack([model(*get_batch(split))[1] for _ in range(iters)]).mean().item()
    model.train()
    return out

def sample(model, n=200):
    start = torch.tensor([encode("\n")])
    return decode(model.generate(start, n)[0].tolist())

if __name__ == "__main__":
    model = Tok()
    print(f"vocab size: {vocab_size}  |  parameters (knobs): {sum(p.numel() for p in model.parameters()):,}")
    print("--- step 0, every knob random ---\n" + sample(model))
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    t0 = time.time()
    for step in range(max_steps + 1):
        if step % 500 == 0:
            l = estimate_loss(model)
            print(f"step {step:5d} | train loss {l['train']:.3f} | val loss {l['val']:.3f} | {time.time()-t0:5.0f}s")
            if step in (500, 1500, max_steps):
                print(f"--- sample at step {step} ---\n" + sample(model))
        xb, yb = get_batch("train")
        _, loss = model(xb, yb)          # 1. guess the next characters, measure the loss
        opt.zero_grad(set_to_none=True)
        loss.backward()                  # 2. backpropagation: which way to turn each knob
        opt.step()                       # 3. gradient descent: nudge every knob a little
    torch.save(model.state_dict(), "tok.pt")
    print("saved tok.pt")
