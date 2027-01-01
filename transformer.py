from pathlib import Path
from torch import nn
import torch

folder = Path(__file__).resolve().parent

text = (folder / "data/input.txt").read_text(encoding='utf-8')

chars = sorted(set(text))
# BPE (Byte Pairing Algorithm) is ideally used.

stoi = {}

for i,char in enumerate(chars):
    stoi[char] = i

def encode(s):
    return [stoi[ch] for ch in s]

def decode(arr):
    s = ""
    for i in arr:
        s+= chars[i]
    return s

tokens = torch.tensor(encode(text))
split = int(0.9*len(tokens))

train = tokens[0:split]
validation_set = tokens[split:]


context_size = 64
vocab_size = len(chars)
width = 128

def get_example(data):
    start = torch.randint(len(data)-context_size, ()).item()
    x = data[start: start+context_size]
    y = data[start+1: start+context_size+1]
    return x,y



class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.wq = nn.Linear(width,width,bias=False)
        self.wk = nn.Linear(width,width,bias=False)
        self.wv = nn.Linear(width,width,bias=False)

    def forward(self,x):
        T = len(x)
        q = self.wq(x) 
        k = self.wk(x) 
        v = self.wv(x)

        mask = torch.tril(torch.ones(T,T))
        scores = q @ k.T / (width ** 0.5) 
        scores = scores.masked_fill(mask==0, -torch.inf)
        weights = torch.nn.functional.softmax(scores,dim=1)

        return weights @ v


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(width)
        self.ln2 = nn.LayerNorm(width)
        self.head = Head()
        
        self.mlp = nn.Sequential(
            nn.Linear(width, 4*width),
            nn.ReLU(),
            nn.Linear(width*4, width)
        )

    def forward(self, x):
        x = x + self.head(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.vocab = nn.Embedding(vocab_size, width)
        self.position = nn.Embedding(context_size, width)
        self.block = Block()
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocab_size)

    def forward(self,ids):
        positions = torch.arange(len(ids))
        x = self.vocab(ids) + self.position[positions]
        x = self.block(x)
        x = self.norm(x)
        return self.output(x)