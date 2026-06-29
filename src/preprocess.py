from PIL import Image, ImageOps
from torchvision import transforms

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])

def prepare_image(image_path):

    image = Image.open(image_path)
    image = image.convert("L")
    image = ImageOps.invert(image)
    image = transform(image)
    image = image.unsqueeze(0)
    return image

