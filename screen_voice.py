import pyautogui
import cv2
import numpy as np
from win32api import GetSystemMetrics

# Function to get playback speed multiplier from the user
def get_playback_speed():
    try:
        speed = float(input("Enter playback speed multiplier (e.g., 0.5 for slow motion, 2 for fast forward): "))
        return max(0.1, speed)  # Ensuring the speed is not less than 0.1
    except ValueError:
        print("Invalid input. Using default speed (1x).")
        return 1

# Specify resolution
resolution = (GetSystemMetrics(0), GetSystemMetrics(1))

# Get playback speed
playback_speed = get_playback_speed()

# Original frame rate
original_fps = 240

# Adjusted frame rate based on playback speed
adjusted_fps = original_fps / playback_speed

# Specify video codec
codec = cv2.VideoWriter_fourcc(*"XVID")

# Specify name of Output file
filename = "Recording.mp4"

# Creating a VideoWriter object
out = cv2.VideoWriter(filename, codec, adjusted_fps, resolution)

# Create an Empty window
cv2.namedWindow("Live", cv2.WINDOW_NORMAL)

# Resize this window
cv2.resizeWindow("Live", 480, 270)

while True:
    # Take screenshot using PyAutoGUI
    img = pyautogui.screenshot()

    # Convert the screenshot to a numpy array
    frame = np.array(img)

    # Convert it from BGR to RGB
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Write it to the output file
    out.write(frame)

    # Optional: Display the recording screen
    cv2.imshow('Live', frame)

    # Stop recording when we press 'q'
    if cv2.waitKey(1) == ord('q'):
        break

# Release the Video writer
out.release()

# Destroy all windows
cv2.destroyAllWindows()
