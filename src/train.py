import torch
from torchvision import datasets
from torchvision import transforms
import matplotlib.pyplot as plt
import torch.nn as nn
from torch.utils.data import DataLoader
from model import CNNClassifier

# Convert images into tensors
transform = transforms.ToTensor()

# Load the dataset
train_dataset = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=transform
)

print(f"Number of images: {len(train_dataset)}")

# Get the first image and its label
image, label = train_dataset[0]

print("Correct Label:", label)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)
    
model = CNNClassifier()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 10
for epoch in range(epochs):
    print(f"Epoch {epoch + 1}/{epochs}")
    running_loss = 0

    for images, labels in train_loader:

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    print(f"Average Loss: {running_loss / len(train_loader):.4f}")

torch.save(model.state_dict(), "models/digit_classifier.pth")

print("Model saved successfully!")

print(model)

# Test the model with one image
output = model(image.unsqueeze(0))

print(output)

# Display the image
plt.imshow(image.squeeze(), cmap="gray")
plt.title(f"Label: {label}")
plt.show()