from socket import CAN_BCM
import tkinter as tk
import numpy as np
import torchvision.transforms as transforms
import torch
from PIL import ImageGrab
from pathlib import Path
from train_mnist_classifier import MNISTClassifier

CANVAS_SIZE = 280
BRUSH_RADIUS = 8

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint_path = Path(__file__).resolve().parent / "runs" / "mnist_classifier.pt"
checkpoint = torch.load(checkpoint_path, map_location=device)  # weights_only=True is fine
model = MNISTClassifier().to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

def clearScreen():
    canvas.delete("all")
    print("[LOG]: Clear screen!")


def canvas_to_tensor():
    x = canvas.winfo_rootx()
    y = canvas.winfo_rooty()
    img = ImageGrab.grab((x,y,x+CANVAS_SIZE, y+CANVAS_SIZE)).convert("L")

    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307, ), (0.3081)),
    ])

    return transform(img).unsqueeze(0) # [1,1,28,28]

def inference():
    data = canvas_to_tensor().to(device)
    with torch.no_grad():
        result = model(data)
        pred = result.argmax(dim=1).item()
    print(f"[LOG]: Predicted digit is {pred}!")



root = tk.Tk()
root.title("Single digit classifier!")
root.geometry("500x350")

# draw area here, 280 x 280, white on black background
canvas = tk.Canvas(
    root, 
    width=CANVAS_SIZE,
    height=CANVAS_SIZE,
    bg="black",
    highlightthickness=1,
    highlightbackground="gray"
)
canvas.pack(pady=10)

def draw(event):
    x, y = event.x, event.y
    canvas.create_oval(
        x - BRUSH_RADIUS, y - BRUSH_RADIUS,
        x + BRUSH_RADIUS, y + BRUSH_RADIUS,
        fill="white",
        outline="white"
    )

canvas.bind("<Button-1>", draw)
canvas.bind("<B1-Motion>", draw)


clear_button = tk.Button(root, text="Clear screen", command=clearScreen)
clear_button.pack()

run_button = tk.Button(root, 
    text="Run Deep Large Big Neural Classifer World Model",
    command=inference
)
run_button.pack()

root.mainloop()
