"""AquaMOF task 1: a small character-level GPT trained from scratch on MOF text records
(AlloyGPT-style), predicting log10(water KH) by generating the digits after 'logkh '.

Usage:
    python train_gpt.py --data data/ --out runs/cpu_small            # small CPU run
    python train_gpt.py --data data/ --out runs/gpu --n_layer 6 --n_embd 256 --steps 20000   # GPU run

Outputs in --out: best.pt (checkpoint), log.csv (training curve), test_predictions.csv, metrics.json
"""
import argparse, json, math, os, random, re, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/")
p.add_argument("--out", default="runs/cpu_small")
p.add_argument("--n_layer", type=int, default=4)
p.add_argument("--n_head", type=int, default=4)
p.add_argument("--n_embd", type=int, default=128)
p.add_argument("--dropout", type=float, default=0.1)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--answer_weight", type=float, default=5.0, help="extra loss weight on the logkh digits")
p.add_argument("--answer_only", action="store_true", help="train only on the logkh digits (no loss on descriptor text)")
p.add_argument("--kh_bin", type=float, default=0.0, help="if >0, write logkh as ONE bin token of this width (e.g. 0.25) instead of digit characters; prediction = probability-weighted bin centre")
p.add_argument("--no_shuffle", action="store_true", help="turn off field-order augmentation")
p.add_argument("--eval_every", type=int, default=250)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(args.out, exist_ok=True)

# ---------------- data ----------------
def load(split):
    return pd.read_csv(os.path.join(args.data, f"{split}.csv"))
tr, va, te = load("train"), load("val"), load("test")

BOS, EOS, PAD = "\x02", "\x03", "\x00"
chars = sorted(set("".join(pd.concat([tr.text, va.text, te.text]))) | {BOS, EOS, PAD})
stoi = {c: i for i, c in enumerate(chars)}; itos = {i: c for c, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)
NCH = len(chars)
LO, HI = -8.5, 3.0
NB = int(round((HI - LO) / args.kh_bin)) if args.kh_bin > 0 else 0
centers = torch.tensor([LO + (k + 0.5) * args.kh_bin for k in range(NB)]) if NB else None
def kh_token(v): return NCH + int(min(NB - 1, max(0, (v - LO) // args.kh_bin)))
V = NCH + NB
def decode_tok(i): return itos[i] if i < NCH else f"<kh{i-NCH}>"

def split_record(t):
    body = t.replace("<mof> ", "").replace(" </mof>", "")
    fields = body.split(" | ")
    return fields[:-1], fields[-1]            # descriptor fields, 'logkh x.xx'

def build(t, shuffle):
    fields, ans = split_record(t)
    if shuffle: fields = random.sample(fields, len(fields))
    prompt = "<mof> " + " | ".join(fields) + " | logkh "
    return prompt, ans.replace("logkh ", "") + " </mof>"

block = max(len(BOS + "".join(build(t, False)) + EOS) for t in pd.concat([tr.text, va.text, te.text])) + 2

def batch(df, n):
    rows = df.text.sample(n, replace=True).tolist()
    X = torch.full((n, block), stoi[PAD]); Y = torch.full((n, block), -100); W = torch.zeros((n, block))
    for i, t in enumerate(rows):
        pr, an = build(t, not args.no_shuffle)
        if NB:
            val = float(an.split(" ")[0])
            ids = encode(BOS + pr) + [kh_token(val)] + encode(" </mof>" + EOS)
        else:
            ids = encode(BOS + pr + an + EOS)
        X[i, :len(ids) - 1] = torch.tensor(ids[:-1]); Y[i, :len(ids) - 1] = torch.tensor(ids[1:])
        W[i, :len(ids) - 1] = 0.0 if args.answer_only else 1.0
        a0 = len(BOS + pr) - 1                     # positions predicting the answer digits
        n_ans = 1 if NB else len(an.split(" ")[0]) + 1   # +1: also learn where the number stops
        W[i, a0:a0 + n_ans] = args.answer_weight
    L = int((Y != -100).sum(1).max())
    return X[:, :L].to(dev), Y[:, :L].to(dev), W[:, :L].to(dev)

# ---------------- model (minimal GPT) ----------------
class Block(nn.Module):
    def __init__(s, d, h, p):
        super().__init__()
        s.h, s.p = h, p
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(p))
    def forward(s, x):
        B, T, C = x.shape
        q, k, v = s.qkv(s.ln1(x)).split(C, 2)
        q, k, v = [t.view(B, T, s.h, C // s.h).transpose(1, 2) for t in (q, k, v)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=s.p if s.training else 0.0)
        x = x + s.proj(y.transpose(1, 2).reshape(B, T, C))
        return x + s.mlp(s.ln2(x))

class GPT(nn.Module):
    def __init__(s):
        super().__init__()
        d = args.n_embd
        s.tok, s.pos = nn.Embedding(V, d), nn.Embedding(block, d)
        s.blocks = nn.ModuleList([Block(d, args.n_head, args.dropout) for _ in range(args.n_layer)])
        s.ln, s.head = nn.LayerNorm(d), nn.Linear(d, V, bias=False)
        s.drop = nn.Dropout(args.dropout)
    def forward(s, idx):
        T = idx.shape[1]
        x = s.drop(s.tok(idx) + s.pos(torch.arange(T, device=idx.device)))
        for b in s.blocks: x = b(x)
        return s.head(s.ln(x))

model = GPT().to(dev)
nparam = sum(p.numel() for p in model.parameters())
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
sched = lambda st: args.lr * min(1, st / 200) * 0.5 * (1 + math.cos(math.pi * min(st, args.steps) / args.steps))

# ---------------- evaluation: generate the logkh digits ----------------
NUM = re.compile(r"^[+-]?\d+(\.\d+)?")
@torch.no_grad()
def predict(df, n_samples=1):
    model.eval(); preds = []
    for t in df.text:
        pr, _ = build(t, False)
        if NB:
            logits = model(torch.tensor([encode(BOS + pr)], device=dev))[0, -1, NCH:]
            preds.append(float((F.softmax(logits, -1).cpu() * centers).sum())); continue
        vals = []
        for k in range(n_samples):
            ids = torch.tensor([encode(BOS + pr)], device=dev)
            out = ""
            for _ in range(8):
                logits = model(ids)[0, -1]
                nxt = int(logits.argmax()) if n_samples == 1 else int(torch.multinomial(F.softmax(logits, -1), 1))
                c = itos.get(nxt, " ")
                if c in " " + EOS: break
                out += c; ids = torch.cat([ids, torch.tensor([[nxt]], device=dev)], 1)
            m = NUM.match(out)
            if m: vals.append(float(m.group()))
        preds.append(np.median(vals) if vals else np.nan)
    model.train(); return np.array(preds)

def score(y, p):
    ok = ~np.isnan(p); mae = np.mean(np.abs(y[ok] - p[ok]))
    r2 = 1 - np.sum((y[ok] - p[ok]) ** 2) / np.sum((y[ok] - y[ok].mean()) ** 2)
    return mae, r2, ok.mean()

# ---------------- training ----------------
print(f"device={dev} params={nparam/1e6:.2f}M vocab={V} block={block} train={len(tr)}")
log, best, t0 = [], 1e9, time.time()
for st in range(1, args.steps + 1):
    for g in opt.param_groups: g["lr"] = sched(st)
    X, Y, W = batch(tr, args.batch)
    logits = model(X)
    l = F.cross_entropy(logits.reshape(-1, V), Y.reshape(-1), reduction="none", ignore_index=-100)
    loss = (l * W.reshape(-1)).sum() / W.sum()
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if st % args.eval_every == 0 or st == args.steps:
        mae, r2, valid = score(va.log_kh.values, predict(va))
        log.append(dict(step=st, loss=loss.item(), val_mae=mae, val_r2=r2, val_parsed=valid))
        print(f"step {st} loss {loss.item():.3f} val MAE {mae:.3f} R2 {r2:.3f} parsed {valid:.0%} ({time.time()-t0:.0f}s)", flush=True)
        if mae < best:
            best = mae; torch.save(dict(model=model.state_dict(), args=vars(args), chars=chars), f"{args.out}/best.pt")
        pd.DataFrame(log).to_csv(f"{args.out}/log.csv", index=False)

# ---------------- test with best checkpoint ----------------
model.load_state_dict(torch.load(f"{args.out}/best.pt")["model"])
pg = predict(te); mae, r2, valid = score(te.log_kh.values, pg)
ps = predict(te, n_samples=10); mae_s, r2_s, _ = score(te.log_kh.values, ps)
pd.DataFrame(dict(coreid=te.coreid, true=te.log_kh, pred_greedy=pg, pred_median10=ps)).to_csv(f"{args.out}/test_predictions.csv", index=False)
res = dict(params=nparam, best_val_mae=best, test_mae_greedy=mae, test_r2_greedy=r2, test_parsed=valid,
           test_mae_median10=mae_s, test_r2_median10=r2_s, minutes=(time.time() - t0) / 60)
json.dump(res, open(f"{args.out}/metrics.json", "w"), indent=2); print(json.dumps(res, indent=2))
