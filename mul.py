import torch
from torch import nn


def examples(input):
    arr = torch.rand(input,2) * 3

    output = (arr[:, 0] * arr[:,1]).unsqueeze(1)
    return arr, output

inputs_train, outputs_train = examples(5000)
inputs_validation, outputs_validation = examples(100)


model = nn.Sequential(
    nn.Linear(2,4),
    nn.ReLU(),
    nn.Linear(4,1)
)

optimizer = torch.optim.AdamW(model.parameters(),lr=0.001)


batch_size = 32

for epoch in range(0,10000):

    for start in range(0,len(inputs_train),batch_size):
        end = start+batch_size
        inputs = inputs_train[start:end]
        expected_outputs = outputs_train[start:end]

        actual_outputs = model(inputs)

        loss = torch.nn.functional.mse_loss(actual_outputs,expected_outputs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if(epoch%10==0):
        outputs = model(inputs_validation)
        expected_outputs = outputs_validation
        loss = torch.nn.functional.mse_loss(outputs,expected_outputs)
        print("Epoch", epoch, loss) 


print(model(torch.ones(1,2)))
print(model(torch.zeros(1,2)))