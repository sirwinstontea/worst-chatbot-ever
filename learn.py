#learn (dummymodel)

#forward pass & loss calculation in dummy.model 
#here: do backpropagation and use optimizer

import torch
from dummymodel import model, vocab_size
from dataprep import batch
import torch.nn as nn

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3) #model.parameters() gets all the params in my model
#lr = learnrate, how big the steps are to minimize the loss function (you know this from gradient descent)

#calling functions from dummymodel.py and learn.py

epoch = 5 #epoch = full dataset passed once
steps_per_epoch = 50 #one learning attempt (one time the parameters get updated)
#choose them however you want

for epoch in range(epoch):
    for step in range(steps_per_epoch): #the full pipeline (forward pass, loss, backprop, optimize, repeat (repeat for steps_per_batch))
        x = batch("train")

        logits = model(x)

        p = logits[:, :-1, :].reshape(-1, vocab_size) #needs to be defined again because you cant import loss functions from other files
        y = x[:, 1:].reshape(-1) #same
        loss = loss = torch.nn.functional.cross_entropy(p, y) #same

        optimizer.zero_grad() #clears old gradients
        loss.backward() #backpropagation: calculates gradients and attributes them to the paramaters
        optimizer.step() #updates the params (using the gradients from backpropogation)

print(loss)

p_trained_model = model(x) #calls the model after training to get it's logits after training