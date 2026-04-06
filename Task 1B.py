import torch
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
import tqdm

train_images, train_labels = torch.load('data/cmnist/train_biased.pt')
test_biased_images, test_biased_labels = torch.load('data/cmnist/test_biased.pt')
test_unbiased_images, test_unbiased_labels = torch.load('data/cmnist/test_unbiased.pt')
train_dataset = TensorDataset(train_images, train_labels)
test_biased_dataset = TensorDataset(test_biased_images, test_biased_labels)
test_unbiased_dataset = TensorDataset(test_unbiased_images, test_unbiased_labels)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_biased_loader = DataLoader(test_biased_dataset, batch_size=64, shuffle=False)
test_unbiased_loader = DataLoader(test_unbiased_dataset, batch_size=64, shuffle=False)

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1)   
        self.bn1   = nn.BatchNorm2d(16)
        self.gelu1 = nn.GELU()
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1)
        self.bn2   = nn.BatchNorm2d(32)
        self.gelu2 = nn.GELU()
        self.pool  = nn.MaxPool2d(kernel_size=4, stride=2)
        self.fc1   = nn.Linear(512, 64)                          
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
    epoch_accuracy /= len(train_dataset)
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}, Accuracy: {epoch_accuracy:.4f}')

def run(loader, name):
    model.eval()
    with torch.no_grad():
        correct = 0
        total = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total
    print(f"{name} Accuracy: {accuracy:.2f}%")
    return accuracy

biased_acc = run(test_biased_loader, "Biased Test Set")
unbiased_acc = run(test_unbiased_loader, "Unbiased Test Set")
