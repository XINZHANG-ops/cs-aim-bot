

import numpy as np
import cv2
from mss import mss
import pyautogui as py
import pydirectinput

import time


top = 0
left = 0
box_width = 1176
box_height = 664
bounding_box = {'top': 0, 'left': 0, 'width': box_width, 'height': box_height}

screen_width, screen_height = box_width, box_height

sct = mss()
# locations = {1: {'x': 100, 'y': 50},
#              2: {'x': 800, 'y': 50},
#              3: {'x': 800, 'y': 500},
#              4: {'x': 100, 'y': 500}, }

locations = {1: {'x': 590, 'y': None},
             2: {'x': 590, 'y': None},
             3: {'x': 590, 'y': None},
             4: {'x': 590, 'y': None}}

# locations = {1: {'x': None, 'y': 0},
#              2: {'x': None, 'y': 0},
#              3: {'x': None, 'y': 0},
#              4: {'x': None, 'y': 0}}
i = 1
while True:
    # sct_img = sct.grab(bounding_box)
    # cv2.imshow('screen', np.array(sct_img))

    current_x, current_y = pydirectinput.position()
    print(current_x, current_y)

    pydirectinput.moveTo(locations[i]['x'], locations[i]['y'], 1, py.easeInOutQuad)

    i += 1

    if i>4:
        i =1

    # if (cv2.waitKey(1) & 0xFF) == ord('q'):
    #     cv2.destroyAllWindows()
    #     break