import torch
from torch.nn import functional as F 
from transformer import GPT, get_example, train, encode,context_size, decode

model = GPT()

optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)

for step in range(1,7001):
    x,y = get_example(train)    
    logits = model(x)
    loss = F.cross_entropy(logits,y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step==1 or step%500==0:
        print(f"step {step} | passage loss {loss.item():.3f}")

ids = torch.tensor(encode("First Citizen: "))

model.eval()


with torch.no_grad():
    for _ in range(500):
        logits =  model(ids[-context_size:])
        probs = F.softmax(logits[-1], dim=0)
        next_id = torch.multinomial(probs,1)
        ids = torch.cat([ids,next_id])

print(decode(ids.tolist()))