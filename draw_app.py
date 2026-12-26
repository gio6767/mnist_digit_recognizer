import tkinter as tk
import torch
from PIL import Image, ImageDraw
from torchvision import transforms
from model import create_model

model = create_model()
model.load_state_dict(torch.load("digit_model.pth", weights_only=True))  # reload
model.eval()                                  # switch to prediction mode

image = Image.new("L", (280, 280), 0)         # hidden black copy of the drawing
pen = ImageDraw.Draw(image)

def paint(event):
    box = [event.x - 10, event.y - 10, event.x + 10, event.y + 10]
    canvas.create_oval(box, fill="white", outline="white")
    pen.ellipse(box, fill=255)

def predict():
    bbox = image.getbbox()                    # find the ink
    if bbox is None:
        result.config(text="Draw something first")
        return
    digit = image.crop(bbox)
    scale = 20 / max(digit.size)              # MNIST digits fit in 20 x 20
    w = max(1, round(digit.width * scale))
    h = max(1, round(digit.height * scale))
    small = Image.new("L", (28, 28), 0)
    small.paste(digit.resize((w, h)), ((28 - w) // 2, (28 - h) // 2))
    x = transforms.ToTensor()(small).unsqueeze(0)   # [1, 1, 28, 28]
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]   # scores -> probabilities
    best = probs.argmax().item()
    result.config(text=f"I see {best} ({probs[best].item():.0%})")

def clear():
    canvas.delete("all")
    pen.rectangle([0, 0, 280, 280], fill=0)
    result.config(text="Draw a digit")

window = tk.Tk()
window.title("Digit Recognizer")
canvas = tk.Canvas(window, width=280, height=280, bg="black")
canvas.pack()
canvas.bind("<Button-1>", paint)
canvas.bind("<B1-Motion>", paint)
result = tk.Label(window, text="Draw a digit", font=("Arial", 18))
result.pack()
tk.Button(window, text="Recognize", command=predict).pack()
tk.Button(window, text="Clear", command=clear).pack()
window.mainloop()