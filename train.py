import torch 
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

from models.model import NeuralNet

#Transforming the images to Tensors

transform = transforms.ToTensor()

#Loading the dataset

train_dataset = torchvision.datasets.MNIST(
    root = './data',
    train = True,
    transform = transform,
    download = True,
)

train_loader = torch.utils.data.DataLoader(
    dataset = train_dataset,
    batch_size = 64,
    shuffle = True,
)

#Creating the model
model = NeuralNet()

#Loss Function

criterion = nn.CrossEntropyLoss()

#Optimizer

optimizer  = optim.Adam(model.parameters() , lr = 0.001)

#Training Loop
epochs = 5

for epoch in range(epochs):
    for images , labels in train_loader:
        #Forward Pass
        outputs = model(images)
        loss = criterion(outputs , labels)

        #Backward Pass and Optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch [{epoch +1}/{epochs}] , Loss: {loss.item():.4f}")
    #print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}")


#Saving the model

torch.save(model.state_dict(), 'model.pth')

print("Model saved successfully!")