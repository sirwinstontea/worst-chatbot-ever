#data-prep
from tokenizer import data
import torch
#data --- every char turned into number (a tensor)

#split into train and val
n = int(0.8*len(data)) #n is a float, turn it into an int
train_data = data[:n] #these are still tensors since data[] is a tensor
test_data = data[n:]

#input for the model
sequence_size = 10 #10 characters at a time are fed into the model

#define the context (t) and target/next token (t+1)
x = train_data[:sequence_size] #X is everything the model sees and can use to predict next token
y = train_data[1:sequence_size+1] #Y is the target: what the model tries to predict. It will check it's prediction against Y
#Y is 1:sequence+1 so that:
# x = 10, 30, 40
# y = 30, 40, 60       ---> y is the number that comes after x

#apply to test data too
x_val = test_data[:sequence_size]
y_val = test_data[1:sequence_size+1]

#get the input for model layer (4x8 tensors)

#sequences are random chunks of data
batch_size = 4 #A batch has 4 sequences

torch.manual_seed(600)

def sequences(split):
 x = train_data if split == "train" else test_data
 p = torch.randint(0, len(x) - sequence_size, [1,]) #gets a random start position in the dataset (start wherefrom we will get our 10 values)
 #len(data) - sequence size so we have enough "space" to get 10 values in next step
 #x is the dataset (either test or train)
 start_position = p.item() #transforms the vector p (i.e. p = [35]) into int: p =35
 sequence = x[start_position:start_position+sequence_size] #sequence goes from 35 to 35+sequence_size (here 45)
 return sequence


#make the batches (the input): stack the sequences as 4xsequence_size tensors=a batch (usage of parallel processing= efficient compute)
def batch(split):
 batches = []
 for i in range(batch_size):
  i = sequences(split) #gets a random sequence
  batches.append(i)  #puts the batch_size (4) random sequences into batches
 batch = torch.stack(batches) #merges all the tensors in batches into batch
 return batch #this is what will be the input for the model

