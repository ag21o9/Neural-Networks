import torch
from torch import nn
from pathlib import Path
from torchvision.datasets import MNIST

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

folder = Path(__file__).resolve().parent

train = MNIST(folder / "data", train=True, download=True)
test = MNIST(folder / "data", train=False, download=True)

inputs_train, outputs_train = train.data.flatten(1)/255, train.targets # 60000 x 784
inputs_validation, outputs_validation = test.data.flatten(1)/255, test.targets # 10000 x 784

batch_size = 32

model = nn.Sequential(
    nn.Linear(784,128),
    nn.ReLU(),
    nn.Linear(128,10)
)

optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

for epoch in range (0,5000):
    for start in range(0,len(inputs_train),batch_size):
        end = start + batch_size
        inputs = inputs_train[start:end]
        expected_outputs = outputs_train[start:end]
        actual_outputs = model(inputs)

        loss = torch.nn.functional.cross_entropy(actual_outputs,expected_outputs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if(epoch%10==0):
        outputs = model(inputs_validation)
        expected_outputs = outputs_validation
        outputs_ans = outputs.argmax(dim=1)
        accuracy = (expected_outputs == outputs_ans).long().sum()/len(outputs_ans)
        print("Accuracy in epoch", epoch, accuracy)