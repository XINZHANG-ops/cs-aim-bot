# importing the required packages
import os
from datetime import datetime
import pyautogui
import cv2
import numpy as np
from werkzeug.utils import secure_filename
from win32api import GetSystemMetrics
# Specify resolution
resolution = (GetSystemMetrics(0), GetSystemMetrics(1))

# Specify video codec
codec = cv2.VideoWriter_fourcc(*"XVID")

now = str(datetime.now())
output_name = secure_filename(f'{now}.mp4')

filename = "Recording.mp4"
# Specify frames rate. We can choose any
# value and experiment with it
fps = 240

# Creating a VideoWriter object
out = cv2.VideoWriter(filename, codec, fps, resolution)

# Create an Empty window
cv2.namedWindow("Live", cv2.WINDOW_NORMAL)

# Resize this window
cv2.resizeWindow("Live", 480, 270)

while True:
    # Take screenshot using PyAutoGUI
    img = pyautogui.screenshot()

    # Convert the screenshot to a numpy array
    frame = np.array(img)

    # Convert it from BGR(Blue, Green, Red) to
    # RGB(Red, Green, Blue)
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

os.system(f"""ffmpeg -i {filename} -filter:v "setpts=PTS/0.1" -an {output_name}""")