import torch
import torch.nn as nn
from torchvision import datasets
from torchvision import transforms
from model import CNNClassifier

model = CNNClassifier()

model.load_state_dict(torch.load("models/digit_classifier.pth"))

model.eval()

transform = transforms.ToTensor()

test_dataset = datasets.MNIST(
    root="../data",
    train=False,
    download=True,
    transform=transform
)

correct = 0
total = len(test_dataset)

with torch.no_grad():

    for image, label in test_dataset:

        output = model(image.unsqueeze(0))

        predicted = torch.argmax(output, dim=1)

        if predicted.item() == label:
            correct += 1

accuracy = (correct / total) * 100

print(f"Accuracy: {accuracy:.2f}%")