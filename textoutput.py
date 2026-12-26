#textoutput

#go from logits of trained model to text output
from learn import p_trained_model #the logits of the trained model
import torch.nn as nn
import torch

#skip probabilities bc: encoder uses ord(), which can't transform probabilities into text, only text into numbers or logits into text
#reverse of ord() is chr()

predicted_tokens = [] #.shape is (number of sequences, sequence_length)

for i in p_trained_model:
    token_i = torch.argmax(i, dim=-1) #argmax picks the highest value from all the logits (scores for possible next tokens) and puts the next tokens with the highest scores into the list
    #dim=-1 tells argmax to return only the highest values of logits, not multiple
    predicted_tokens.append(token_i)

#turn elements in predicted_tokens into words

predicted_words = []

for i in predicted_tokens: #i is one sequence of predicted token id's
    #i needs to be int
    i_list = i.tolist()
    predicted_word = "" #empty string to fill up, later put into the list predicted_words
    for r in i_list:
        predicted_word += chr(r) #this is the text output  #+= means add the new word_r to the other word_r's
predicted_words.append(predicted_word)

print(predicted_words) #output is the predicted sequence
print(predicted_tokens)
print(p_trained_model)