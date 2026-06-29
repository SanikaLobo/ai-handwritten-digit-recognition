import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision import datasets
from torchvision import transforms
from model import CNNClassifier
import random
from preprocess import prepare_image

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

# Create a figure (window) that is 8 inches by 8 inches
plt.figure(figsize=(8, 8))

# Repeat the following code 9 times
for i in range(9):

    # Pick a random number between 0 and 9999
    index = random.randint(0, len(test_dataset) - 1)

    # Get that image and its correct label
    image, label = test_dataset[index]

    # Turn off gradient tracking because we're only predicting
    with torch.no_grad():

        # Ask the model to predict the digit
        output = model(image.unsqueeze(0))

    # Convert raw scores (logits) into probabilities
    probabilities = F.softmax(output, dim=1)

    # Find the digit with the highest probability
    predicted = torch.argmax(output, dim=1)

    # Get the confidence percentage of the predicted digit
    confidence = probabilities[0][predicted.item()] * 100

    # Create the next subplot in a 3×3 grid
    plt.subplot(3, 3, i + 1)

    # Display the handwritten digit
    plt.imshow(image.squeeze(), cmap="gray")

    # Display prediction, confidence and actual answer above the image
    plt.title(
        f"P:{predicted.item()} ({confidence:.1f}%)\nA:{label}"
    )

    # Hide x and y axis numbers
    plt.axis("off")

# Automatically adjust spacing between images
plt.tight_layout()

# Show the complete window
plt.show()