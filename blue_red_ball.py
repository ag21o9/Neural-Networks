import torch
from torch import nn


def examples(input):
    arr = torch.rand(input,2)*2 - 1

    inputs_x, inputs_y = arr[:,0], arr[:,1]
    output = (inputs_x ** 2 + inputs_y ** 2 > 0.5**2).long()
    return arr, output



# print(examples(3))


inputs_train, outputs_train = examples(5000)
inputs_validation, outputs_validation = examples(100)

model = nn.Sequential(
    nn.Linear(2,64),
    nn.ReLU(),
    nn.Linear(64,2)
)

optimizer = torch.optim.AdamW(model.parameters(),lr=0.001)


batch_size = 32

for epoch in range(0,10000):

    for start in range(0,len(inputs_train),batch_size):
        
        end = start+batch_size


        inputs = inputs_train[start:end]
        expected_outputs = outputs_train[start:end]  # [0,1,1,0]
        actual_outputs = model(inputs) # [[4,10],[5,20], [10,30], [25,6]]

        loss = torch.nn.functional.cross_entropy(actual_outputs,expected_outputs)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if(epoch%10==0):
        outputs = model(inputs_validation)
        expected_outputs = outputs_validation
        outputs_ans = (outputs[:,0]< outputs[:,1]).long()
        loss = (expected_outputs == outputs_ans).long().sum()/len(outputs_ans)
        print("Epoch", epoch, loss) 


# print(model(torch.ones(1,2)))
# print(model(torch.zeros(1,2)))