from torch.nn.modules import loss
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn as nn
import tqdm
import matplotlib.pyplot as plt

train_set = datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
test_set = datasets.MNIST(root='./data', train=False, download=True, transform=transforms.ToTensor())
train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
test_loader = DataLoader(test_set, batch_size=64, shuffle=False)

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1)   
        self.bn1   = nn.BatchNorm2d(16)
        self.gelu1 = nn.GELU()
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1)  
        self.bn2   = nn.BatchNorm2d(32)
        self.gelu2 = nn.GELU()
        self.pool  = nn.MaxPool2d(kernel_size=4, stride=2)
        self.fc1   = nn.Linear(512, 64)                          # 32*4*4=512
        self.gelu3 = nn.GELU()
        self.fc2   = nn.Linear(64, 10)

    def forward(self, x):
        x = self.pool(self.gelu1(self.bn1(self.conv1(x))))  
        x = self.pool(self.gelu2(self.bn2(self.conv2(x))))  
        x = x.view(x.size(0), -1)                           
        x = self.gelu3(self.fc1(x))
        x = self.fc2(x)
        return x                                     

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

num_epochs = 10
loss_history = []
accuracy_history = []

print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")

model.train()
for epoch in range(num_epochs):
    epoch_loss = 0.0
    epoch_accuracy = 0.0
    for images, labels in tqdm.tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}', leave=False): 
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        epoch_loss += loss.item()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        epoch_accuracy += (outputs.argmax(dim=1) == labels).sum().item()
    epoch_loss /= len(train_loader)
    epoch_accuracy /= len(train_set)
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}, Accuracy: {epoch_accuracy:.4f}')  
    accuracy_history.append(epoch_accuracy)
    loss_history.append(epoch_loss)

# Eval
model.eval()
with torch.no_grad():
    correct = 0
    total = 0
    for images, labels in test_loader:                        
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
print(f'Test Accuracy: {100 * correct / total:.2f}%')

# plot curves
plt.plot(accuracy_history, label='Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training Progress')
plt.legend()
plt.savefig('training_progress.png')
plt.show()

# loss
plt.plot(loss_history, label='Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss')
plt.legend()
plt.savefig('training_loss.png')
plt.show()


# Plot filters
conv1_weights = model.conv1.weight.data.clone().cpu()
num_filters = conv1_weights.shape[0]
fig, axes = plt.subplots(4, 8, figsize=(12, 6))
for idx in range(num_filters):
    ax = axes[idx // 8, idx % 8]
    filt = conv1_weights[idx, 0, :, :]
    filt = (filt - filt.min()) / (filt.max() - filt.min() + 1e-8)
    ax.imshow(filt.numpy(), cmap='gray', interpolation='nearest')
    ax.axis('off')
    ax.set_title(f'Filter {idx}', fontsize=8)
plt.suptitle('First Conv Layer Filters', fontsize=14)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('conv1_filters.png')
plt.show()