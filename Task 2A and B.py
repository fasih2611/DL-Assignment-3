import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn as nn
import tqdm
import numpy as np
import matplotlib.pyplot as plt
from torchvision.models import resnet18
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.RandomHorizontalFlip(p=0.5),
])

train_set = datasets.STL10(root='./data', split='train', download=True, transform=transform)
test_set  = datasets.STL10(root='./data', split='test',  download=True, transform=transform)
train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_set,  batch_size=64, shuffle=False)

STL10_CLASSES = ['airplane', 'bird', 'car', 'cat', 'deer',
                 'dog', 'horse', 'monkey', 'ship', 'truck']

model = resnet18(pretrained=True).to(device)
model.fc = nn.Linear(model.fc.in_features, 10).to(device)

for param in model.parameters():
    param.requires_grad = False
for param in model.fc.parameters():
    param.requires_grad = True

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.001)

num_epochs = 20
accuracy_history = []
loss_history = []

model.train()
for epoch in range(num_epochs):
    epoch_loss = 0.0
    epoch_correct = 0
    epoch_total = 0

    for images, labels in tqdm.tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}', leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss    += loss.item()
        epoch_correct += (outputs.argmax(dim=1) == labels).sum().item()
        epoch_total   += labels.size(0)

    epoch_loss     /= len(train_loader)
    epoch_accuracy  = epoch_correct / epoch_total
    print(f"Epoch {epoch+1}/{num_epochs} - Loss: {epoch_loss:.4f} - Accuracy: {epoch_accuracy:.4f}")
    accuracy_history.append(epoch_accuracy)
    loss_history.append(epoch_loss)

model.eval()
correct = 0
total   = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total   += labels.size(0)
        correct += (predicted == labels).sum().item()
print(f"Test Accuracy: {100 * correct / total:.2f}%")

raw_test_set = datasets.STL10(root='./data', split='test', download=False,
                               transform=transforms.ToTensor())

correct_samples   = []
incorrect_samples = []

model.eval()
with torch.no_grad():
    for idx in range(len(test_set)):
        norm_img, label = test_set[idx]
        raw_img, _      = raw_test_set[idx]
        pred = int(model(norm_img.unsqueeze(0).to(device)).argmax(dim=1))

        if pred == label and len(correct_samples) < 2:
            correct_samples.append((raw_img, norm_img, label, pred))
        elif pred != label and len(incorrect_samples) < 2:
            incorrect_samples.append((raw_img, norm_img, label, pred))

        if len(correct_samples) == 2 and len(incorrect_samples) == 2:
            break

samples = correct_samples + incorrect_samples
for param in model.layer4.parameters():
    param.requires_grad = True

cam = GradCAM(model=model, target_layers=[model.layer4[-1]])
fig, axes = plt.subplots(4, 2, figsize=(8, 16))
status_labels = ['Correct', 'Correct', 'Incorrect', 'Incorrect']
for row, (raw_img, norm_img, label, pred) in enumerate(samples):
    raw_np = raw_img.permute(1, 2, 0).numpy()
    with torch.enable_grad():                                          
        grayscale_cam = cam(input_tensor=norm_img.unsqueeze(0).to(device))[0]
    overlaid = show_cam_on_image(raw_np, grayscale_cam, use_rgb=True)
    axes[row, 0].imshow(raw_np)
    axes[row, 0].set_title(f"{status_labels[row]}\nTrue: {STL10_CLASSES[label]} | Pred: {STL10_CLASSES[pred]}", fontsize=9)
    axes[row, 0].axis('off')
    axes[row, 1].imshow(overlaid)
    axes[row, 1].set_title("GradCAM heatmap", fontsize=9)
    axes[row, 1].axis('off')

plt.tight_layout()
plt.savefig('gradcam_results.png', dpi=150, bbox_inches='tight')
plt.show()