import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from vocabulary_400 import vocabulary, label_to_id




class MyDataset(torch.utils.data.Dataset):
    def __init__(self):
        super(MyDataset, self).__init__()
        data = pd.read_csv(r"C:\Users\Cassterss\Documents\Python\code\agent\agent_commands_400.csv",
        encoding="utf-8")
        
        max_pad = 0
        print(max_pad)
        x_global = []
        y_global = []
        texts = data['text'].str.lower().tolist()
        label = data['label']
        for text in texts:
            text = text.split()
            if len(text) > max_pad:
                max_pad = len(text)

        for text,label in zip(texts, label):
            tokens = []
            text = text.split()
            for text_one in text:
                if text_one in vocabulary:
                    tokens.append(vocabulary[text_one])
                else: 
                    tokens.append(vocabulary["UNK"])
            need = max_pad - len(tokens) 
            for i in range(need):
                tokens.append(vocabulary["PAD"])

            x_global.append(tokens)
            y_global.append(label_to_id[label])

        self.x = torch.tensor(x_global)
        self.y = torch.tensor(y_global, dtype=torch.long)

    def __getitem__(self, index):
        return self.x[index], self.y[index]

    def __len__(self):
        return len(self.x)

dataset = MyDataset()
DataLoader = DataLoader(dataset=dataset, batch_size=16, shuffle=True)

class MyModule(nn.Module):
    def __init__(self):
        super(MyModule, self).__init__()
        self.l1 = nn.Embedding(num_embeddings=117, embedding_dim=16)
        self.l2 = nn.Linear(16, 32)
        self.l3 = nn.Linear(32, 16)
        self.l4 = nn.Linear(16, 4)
        self.rely = nn.ReLU()


    def forward(self, x):
        x = self.l1(x)# [16, 4, 16]
        x = x.mean(dim=1)     # [16, 16] 
        x = self.rely(x)
        x = self.l2(x)
        x = self.rely(x)
        x = self.l3(x)
        x = self.rely(x)
        x = self.l4(x)
        return x
def encode(text, max_len):
    words = text.lower().split()

    tokens = []

    for word in words:
        tokens.append(vocabulary.get(word, vocabulary["UNK"]))

    while len(tokens) < max_len:
        tokens.append(vocabulary["PAD"])

    return torch.tensor([tokens], dtype=torch.long)
model = MyModule()
model.train()
ln = 0.001
loss_fn = nn.CrossEntropyLoss()
optims = torch.optim.Adam(model.parameters(), lr=ln)
epochs = 50
persent = 0
print('Обучение началось')
for epoch in range(epochs):
    for x,y in DataLoader:
        y_pred = model(x)
        print("y_pred:", y_pred.size())
        print("y:", y.size())

        loss = loss_fn(y_pred,y)

        optims.zero_grad()
        loss.backward()
        optims.step()

    if epochs % 1 == 0:
        persent += 10
        print(persent)

model.eval()
one = encode('закрой пожалуйста браузер', max_len=6)

y = model(one)
sigmoid = nn.Softmax()
res = sigmoid(y)
print(res)
res = torch.argmax(y)
if res.item() == 0:
    print('Браузер открыт')
elif res.item() == 1:
    print('Браузер закрыт')
elif res.item() == 2:
    print('Vpn включен')
elif res.item() == 3:
    print('Vpn выключен')