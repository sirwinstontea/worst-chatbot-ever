#tokenizer

import torch #library with all functions for ml
from datasets import load_dataset #acesses datasets from huggingface (tiny stories dataset)

#load dataset (text)
ds = load_dataset("roneneldan/TinyStories", split="train[:200]") #takes 5% of a 1mil char dataset
text = "END".join(ds["text"]) #join the text so it is in correct format

#isolate characters
chars = sorted(list(set(text))) #a list of all the characters that are in the text
# corresponds to all of the possible output chars of the llm
no_chars = len(chars)

#encode characters (=tokenize) (characters --> numbers that stand for them)
chars_ord = list(str(chars)) #convert everything into str so ord() can be used
encoded = [] #the list of encoded characters from the dataset chars

def encode(x): #argument (here = x) is the input you give a function (x is the input dataset that needs to be encoded)
 for i in x:
        encoded.append(ord(i)) #gives unicode number to each character and puts into encoded[]
 return encoded

#encoded[] is a list, pytorch needs a tensor to work with
data = torch.tensor(encode(text)) #data is a tensor with all the encoded characters from the text

