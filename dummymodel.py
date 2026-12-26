#bigram
#simple model to test if the rest of the code works

from dataprep import batch, sequence_size
from tokenizer import data
import torch
import torch.nn as nn
from transformers import GPT2Config, GPT2LMHeadModel
import torch.nn as nn

x = batch("train") #x=input for the model
vocab_size = int(data.max()) +1 #how many different tokens there are, here=8483
#data.max() gives maximum length of data, +1 accounts for that we start counting at 0 (always in programming)

model = torch.nn.Embedding(vocab_size, vocab_size) #simplest model:  a table which assings vectors to tokens (embedding):
#                    score for next char →
#                    0      1      2   ...  8482
#row 0   (char 0)  [ 0.3,  -1.2,   0.7, ...  ]
#row 1   (char 1)  [ ...                      ]
#row 97  (char 97) [ ...                      ]
#...
#row 8482          [ ...                      ]`
#thus it takes vocab_size twice, and attaches a matrix to the tokens.
#The tokens it's exposed to are x (thus model(x))

logits = model(x) #logits p are the output of the model. This is the output table
# the table/logits are completely random, because the model hasn't learned anything yet
print(logits.shape) #torch.Size([4, 10, 8483]) this is the way the table is given as output (the full table is hidden, but it has been computed)
#visualized: 4 stacks of tables of 10 rows (which token was the input) and 8483 colums (8483 possible tokens predicted)

#reformat to compare p and y
p = logits[:,:-1] #use logits output, but drop the tenth row (tenth row contains the prediction for the 11th token, which isnt in x)
y = x[:,1:] #4 stacks of tables of 10 rows (token input), 1 correct answer
#result:
# p =                 p1    p2   p3  p4  .... (logits: for every single token that exists, they determine how likely the token following char1 is)
#           char 1     4   0.8   1    3   (p_i is the token that follows char 1)
#           char 2
# char 10 would have p_i for the 11th token, which isn't in x = batch("train") (because it's lenght is max 10 characters)

#crossentropy expects rows for p and y with the results
y = y.reshape(-1) #reshape turns the 4 stacks into one table, -1 means it figures out formatting itself
p = p.reshape(-1, vocab_size) #vocab_size tells it there need to be vocab_size columns

#calculate loss (compare p and y)
loss = torch.nn.functional.cross_entropy(p, y)
print(loss)

#all elements of model(x) are called parameters (it adjusts the parameters (a cell of char_i X p_i) during learning)