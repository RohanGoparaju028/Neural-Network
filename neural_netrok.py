import os 
import torch 
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets,transforms

#First we are checking for the presence of any accelarators in the system
devices = None

if torch.accelerator.is_available():
    device = torch.accelerator.current_accelerator().type 
else:
    device = "cpu"
print(f"using{device} device")
#Constructing a neural network with forward propogation
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flattern = nn.Flatten()
        self.linear = nn.Sequential(
            nn.Linear(28*28,512),
            nn.ReLU(),
            nn.Linear(512,512),
            nn.ReLU(),
            nn.Linear(512,10)
        )
    def forward(self,x):
        x = self.flattern(x)
        return self.linear(x)
model = NeuralNetwork().to(device)
print(model)
X = torch.rand(1,28,28,device=device)
logit = model(X)
#Now we are applying the softmax function 
logit_softmax = nn.Softmax(dim=1)(logit)
y_pred = logit_softmax.argmax(1)
print(f"Predicted class:{y_pred}") 
input_image = torch.rand(3,28,28)
print(input_image.size())
flatter = nn.Flatten()
flatter_image = flatter(input_image)
print(flatter_image.size())
layer1 = nn.Linear(in_features=28*28,out_features=20)
hidden = layer1(flatter_image)
print(hidden.size())
print(f"Before applying the activation function:{hidden}")
hidden = nn.ReLU()(hidden)
print(f"After applying the activation function:{hidden}")
seq_model = nn.Sequential(
    flatter,
    layer1,
    nn.ReLU(),
    nn.Linear(20,10)
)
logits = seq_model(input_image)
softmax = nn.Softmax(dim=1)
prob = softmax(logits)
print(f"Model structure:{model}\n\n")
for name,param in model.named_parameters():
    print(f"Layer: {name} | Size: {param.size()} | Values : {param[:2]} \n")
    