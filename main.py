import time
import numpy as np
import cv2
import torch
import tensorflow as tf 
from tensorflow.keras import layers, models
from tensorflow.keras.models import cifar10
import matplotlib.pyplot as plt

from pynput.keyboard import Controller as KeyboardController, Key
from pynput.mouse import Controller as MouseController


SCREEN_WIDTH = 800
SCREEN_HEIGHT = 600
FPS = 10  # AI decisions per second

keyboard = KeyboardController()
mouse = MouseController()

device = "cuda" if torch.cuda.is_available() else "cpu"


class SimpleCNN(torch.nn.Module):
    def __init__(self, num_actions=5):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, 3, stride=2),
            torch.nn.ReLU(),
            torch.nn.Conv2d(16, 32, 3, stride=2),
            torch.nn.ReLU(),
            torch.nn.Flatten(),
            torch.nn.Linear(32 * 97 * 72, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, num_actions)
        )

    def forward(self, x):
        return self.net(x)

num_actions = 5
model = SimpleCNN(num_actions).to(device)
model.eval()  # inference mode (no training yet)


ACTIONS = {
    0: "forward",
    1: "backward",
    2: "left",
    3: "right",
    4: "attack",
}

def perform_action(action_id):
    action = ACTIONS[action_id]

    if action == "forward":
        keyboard.press("w")
        time.sleep(0.1)
        keyboard.release("w")

    elif action == "backward":
        keyboard.press("s")
        time.sleep(0.1)
        keyboard.release("s")

    elif action == "left":
        keyboard.press("a")
        time.sleep(0.1)
        keyboard.release("a")

    elif action == "right":
        keyboard.press("d")
        time.sleep(0.1)
        keyboard.release("d")

    elif action == "attack":
        mouse.click(mouse.position)


def capture_screen():
    # Simple OpenCV screen capture (works best on Windows)
    img = np.array(cv2.cvtColor(
        np.array(cv2.imread("dummy.jpg")) if False else np.zeros((SCREEN_HEIGHT, SCREEN_WIDTH, 3), dtype=np.uint8),
        cv2.COLOR_BGR2RGB
    ))
    return img

def preprocess(img):
    img = cv2.resize(img, (400, 300))
    img = img / 255.0
    img = np.transpose(img, (2, 0, 1))  # HWC → CHW
    tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0).to(device)
    return tensor


def main():
    print("AI started. Press Ctrl+C to stop.")

    while True:
        start_time = time.time()

        # 1) Capture screen
        frame = capture_screen()

        # 2) Preprocess
        state = preprocess(frame)

        # 3) Model prediction
        with torch.no_grad():
            logits = model(state)
            action_id = torch.argmax(logits, dim=1).item()

        # 4) Perform action
        perform_action(action_id)

        # FPS control
        elapsed = time.time() - start_time
        sleep_time = max(0, (1 / FPS) - elapsed)
        time.sleep(sleep_time)

if __name__ == "__main__":
    main()
