import pygame
from PIL import Image, ImageOps
from torchvision import transforms
import torch
import torch.nn.functional as F
from model import CNNClassifier

# -----------------------------
# Image preprocessing
# -----------------------------
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])

# -----------------------------
# Load trained model
# -----------------------------
model = CNNClassifier()
model.load_state_dict(torch.load("models/digit_classifier.pth"))
model.eval()

# -----------------------------
# Initialize pygame
# -----------------------------
pygame.init()

WIDTH = 600
HEIGHT = 600

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Draw a Digit")
screen.fill((255, 255, 255))

# Bounding box coordinates
xmin = WIDTH
ymin = HEIGHT
xmax = 0
ymax = 0


def predict_drawing():

    global xmin, ymin, xmax, ymax

    # Nothing drawn
    if xmax == 0 and ymax == 0:
        print("Please draw a digit first!")
        return

    image = Image.open("drawing.png")

    # Crop around the digit
    padding = 20

    left = max(0, xmin - padding)
    top = max(0, ymin - padding)

    right = min(WIDTH, xmax + padding)
    bottom = min(HEIGHT, ymax + padding)

    image = image.crop((left, top, right, bottom))

    # Save cropped image for debugging
    image.save("cropped.png")

    # Convert to grayscale
    image = image.convert("L")

    # Make it look like MNIST
    image = ImageOps.invert(image)

    # Apply preprocessing
    image = transform(image)

    # Add batch dimension
    image = image.unsqueeze(0)

    # Predict
    with torch.no_grad():
        output = model(image)

    probabilities = F.softmax(output, dim=1)

    predicted = torch.argmax(output, dim=1)

    confidence = probabilities[0][predicted.item()] * 100

    print(f"\nPrediction : {predicted.item()}")
    print(f"Confidence : {confidence:.2f}%\n")


running = True

while running:

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.KEYDOWN:

            # Clear screen
            if event.key == pygame.K_c:

                screen.fill((255, 255, 255))

                xmin = WIDTH
                ymin = HEIGHT

                xmax = 0
                ymax = 0

            # Save & Predict
            if event.key == pygame.K_s:

                pygame.image.save(screen, "drawing.png")

                predict_drawing()

    # Draw while left mouse button is held
    if pygame.mouse.get_pressed()[0]:

        x, y = pygame.mouse.get_pos()

        xmin = min(xmin, x)
        ymin = min(ymin, y)

        xmax = max(xmax, x)
        ymax = max(ymax, y)

        pygame.draw.circle(
            screen,
            (0, 0, 0),
            (x, y),
            8
        )

    pygame.display.update()

pygame.quit()