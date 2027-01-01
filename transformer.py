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


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(vocab_size, width)
        self.position = nn.Embedding(context_size, width)
        self.block = Block()
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocab_size)


