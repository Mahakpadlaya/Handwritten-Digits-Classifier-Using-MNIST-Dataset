import torch
import torch.nn as nn

class NeuralNet(nn.Module):

    def __init__(self):
        super(NeuralNet , self).__init__()
        #First Layer
        self.fc1 = nn.Linear(28*28, 128)

        #Activation 
        self.relu = nn.ReLU()

        #Second Layer
        self.fc2 = nn.Linear(128 , 64)

        #Output Layer

        self.fc3 = nn.Linear(64 , 10)

    def forward(self, x):

        #Flatten the input
        
        x = x.view(-1 , 28*28)

        #Pass Through each Layer

        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)

        return x