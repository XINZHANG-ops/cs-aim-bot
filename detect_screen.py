# YOLOv5 🚀 by Ultralytics, GPL-3.0 license
"""
Run inference on images, videos, directories, streams, etc.

Usage:
    $ python path/to/detect.py --weights yolov5s.pt --source 0  # webcam
                                                             img.jpg  # image
                                                             vid.mp4  # video
                                                             path/  # directory
                                                             path/*.jpg  # glob
                                                             'https://youtu.be/Zgi9g1ksQHc'  # YouTube
                                                             'rtsp://example.com/media.mp4'  # RTSP, RTMP, HTTP stream
"""

import os
import sys
from pathlib import Path
import time
import cv2
import torch
import torch.backends.cudnn as cudnn

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from models.common import DetectMultiBackend
from utils.general import (LOGGER, check_file, check_img_size, check_imshow, check_requirements, colorstr,
                           increment_path, non_max_suppression, print_args, strip_optimizer, xyxy2xywh)
from utils.plots import Annotator, colors, save_one_box
from utils.torch_utils import select_device, time_sync

from utils.augmentations import letterbox
import numpy as np
from mss import mss
import pydirectinput
import win32api, win32con
import math
import matplotlib.pyplot as plt

@torch.no_grad()

def scale_coords(img1_shape, coords, img0_shape, ratio_pad=None):
    # Rescale coords (xyxy) from img1_shape to img0_shape
    if ratio_pad is None:  # calculate from img0_shape
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])  # gain  = old / new
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2  # wh padding
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]

    coords[:, [0, 2]] -= pad[0]  # x padding
    coords[:, [1, 3]] -= pad[1]  # y padding
    coords[:, :4] /= gain
    clip_coords(coords, img0_shape)
    return coords


def clip_coords(boxes, shape):
    # Clip bounding xyxy bounding boxes to image shape (height, width)
    if isinstance(boxes, torch.Tensor):  # faster individually
        boxes[:, 0].clamp_(0, shape[1])  # x1
        boxes[:, 1].clamp_(0, shape[0])  # y1
        boxes[:, 2].clamp_(0, shape[1])  # x2
        boxes[:, 3].clamp_(0, shape[0])  # y2
    else:  # np.array (faster grouped)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, shape[1])  # x1, x2
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, shape[0])  # y1, y2

def find_most_similar_box(x, y, last_frame_axys):
    v = np.array([x, y])
    m = np.array([i[1:] for i in last_frame_axys])
    idx = np.argmin(np.sum((m - v) ** 2, axis=1))
    diff = v - m[idx, :]
    dist = np.sqrt(sum(diff**2))
    x_, y_ = tuple(m[idx, :])
    return x_, y_, dist, math.degrees(math.atan2(diff[1], diff[0]))

def find_most_similar_xy(x, y, x_pred, y_pred):
    v = np.array([x, y])
    v_pred = np.array([x_pred, y_pred])
    diff = v - v_pred
    dist = np.sqrt(sum(diff**2))
    return dist, math.degrees(math.atan2(diff[1], diff[0]))

def run(weights='yolov5s.pt',  # model.pt path(s)
        top=0,  # top coordinate of game screen, very top is 0
        left=0,  # left coordinate of game screen, very left is 0
        box_width=1176,  # game window width
        box_height=664,  # game window height
        imgsz=(640, 640),  # inference size (height, width)
        stream_window=False, # if show another window for boxes
        conf_thres=0.25,  # confidence threshold
        iou_thres=0.45,  # NMS IOU threshold
        max_det=1000,  # maximum detections per image
        device='',  # cuda device, i.e. 0 or 0,1,2,3 or cpu
        classes=None,  # filter by class: --class 0, or --class 0 2 3
        agnostic_nms=False,  # class-agnostic NMS
        line_thickness=3,  # bounding box thickness (pixels)
        hide_labels=False,  # hide labels
        hide_conf=False,  # hide confidences
        half=False,  # use FP16 half-precision inference
        dnn=False,  # use OpenCV DNN for ONNX inference
        take_move=True
        ):

    # Load model
    device = select_device(device)
    model = DetectMultiBackend([weights], device=device, dnn=dnn)
    stride, names, pt, jit, onnx, engine = model.stride, model.names, model.pt, model.jit, model.onnx, model.engine
    imgsz = check_img_size(imgsz, s=stride)  # check image size

    # Half
    half &= (pt or jit or engine) and device.type != 'cpu'  # half precision only supported by PyTorch on CUDA
    if pt or jit:
        model.model.half() if half else model.model.float()

    # Run inference
    model.warmup(imgsz=(1, 3, *imgsz))  # warmup
    dt, seen = [0.0, 0.0, 0.0], 0

    bounding_box = {'top': 0, 'left': 0, 'width': box_width, 'height': box_height}

    screen_width, screen_height = box_width, box_height

    sct = mss()

    pTime = 0


    frame_counter = 0
    frame_boxes = []
    frame_periods = []

    dist_pre, degree_pre = 1, 1
    while True:
        frame_start_time = time.time()

        im0 = np.array(sct.grab(bounding_box))[:,:,0:3]
        im0 = np.ascontiguousarray(im0)
        # Padded resize
        im = letterbox(im0, imgsz, stride=stride, auto=pt)[0]

        # Convert
        im = im.transpose((2, 0, 1))[::-1]  # HWC to CHW, BGR to RGB
        im = np.ascontiguousarray(im)


        im = torch.from_numpy(im).to(device)
        im = im.half() if half else im.float()  # uint8 to fp16/32
        im /= 255  # 0 - 255 to 0.0 - 1.0
        if len(im.shape) == 3:
            im = im[None]  # expand for batch dim

        # Inference
        pred = model(im)

        # NMS
        pred = non_max_suppression(pred, conf_thres, iou_thres, classes, agnostic_nms, max_det=max_det)

        # Process predictions
        for i, det in enumerate(pred):  # per image
            seen += 1

            gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]  # normalization gain whwh
            annotator = Annotator(im0, line_width=line_thickness, example=str(names))

            if len(det): # det are all boxes predicted
                frame_counter += 1
                # Rescale boxes from img_size to im0 size
                det[:, :4] = scale_coords(im.shape[2:], det[:, :4], im0.shape).round()

                area_locs = []

                for *xyxy, conf, cls in reversed(det):
                    c = int(cls)  # integer class
                    # if c == 14: # 14 is person
                    xywh = (xyxy2xywh(torch.tensor(xyxy).view(1, 4)) / gn).view(-1).tolist()  # normalized xywh
                    x = top + xywh[0] * screen_width
                    y = left + xywh[1] * screen_height

                    target_width = xywh[2]
                    target_height = xywh[3]
                    area = target_width * screen_width * target_height * screen_height
                    area_locs.append((round(area, 3), x, y, target_width, target_height))
                    #current_x, current_y = pydirectinput.position()

                    if stream_window:
                        label = None if hide_labels else (names[c] if hide_conf else f'{names[c]} {conf:.2f}')
                        annotator.box_label(xyxy, label, color=colors(c, True))

                frame_boxes.append(area_locs)
                area, x, y, w_, h_ = sorted(area_locs, key=lambda axy: axy[0], reverse=True)[0]

                # move2_x = int(x)
                # #move2_y = int(y - h_ * 1 / 3)
                # move2_y = int(y)
                # x_current, y_current = pydirectinput.position()
                #
                # #  find_most_similar_xy(x, y, x_pred, y_pred)
                # if frame_counter == 2:
                #     dist, degree = find_most_similar_xy(move2_x, move2_y, x_current, y_current)
                #     finished_ratio = (dist_pre - dist)/dist_pre
                #     if finished_ratio >= 0.9:
                #         pydirectinput.moveTo(move2_x, move2_y)
                #     else:
                #         x_diff = move2_x - x_current
                #         y_diff = move2_y - y_current
                #         x_diff = x_diff / finished_ratio
                #         y_diff = y_diff / finished_ratio
                #         pydirectinput.moveTo(int(move2_x + x_diff), int(move2_x + y_diff))
                #     print('frame2', dist_pre, dist, finished_ratio, move2_x, move2_y)
                #     for _ in range(2):
                #         pydirectinput.click(button='left')
                #     frame_counter = 0
                #     dist_pre, degree_pre = 1, 1
                # else:
                #     dist_pre, degree_pre = find_most_similar_xy(move2_x, move2_y, x_current, y_current)
                #     print('frame1', dist_pre, move2_x, move2_y)
                #     pydirectinput.moveTo(move2_x, move2_y)



                #for _ in range(2):
                current_x, current_y = pydirectinput.position()
                #dist, degree = find_most_similar_xy(x, y, current_x, current_y)
                move2_x = int(x)

                if round(w_*h_, 4) >= 0.01:
                    move2_y = int(y - screen_height * h_ * 1 / 2.3)
                else:
                    move2_y = int(y - screen_height * h_ * 1 / 2.5)

                x_diff = move2_x - current_x
                # y_diff = move2_y - current_y
                # y_diff = y_diff / 0.999
                abs_x_diff = np.abs(x_diff)
                factor = screen_width/1920

                if abs_x_diff <= 30*factor:
                    x_diff = x_diff / 0.8
                elif abs_x_diff > 30*factor and abs_x_diff <= 100*factor:
                    x_diff = x_diff / 0.7
                elif abs_x_diff > 100*factor and abs_x_diff <= 500*factor:
                    x_diff = x_diff / 0.685
                elif abs_x_diff > 500 * factor and abs_x_diff <= 600 * factor:
                    x_diff = x_diff / 0.67
                else:
                    x_diff = x_diff / 0.65
                print(f'target at : x:{move2_x}, y:{move2_y}, area: {round(w_*h_, 4)}', abs_x_diff)
                if take_move:
                    pydirectinput.moveTo(min([screen_width, int(current_x + x_diff)]), move2_y, _pause=False)
                    #pydirectinput.moveTo(move2_x, move2_y, _pause=False)
                    for _ in range(3):
                        pydirectinput.click(button='left')
                    print('########')

        # frame_end_time = time.time()
        # frame_counter += 1
        # frame_taking_ms = 1000 * (frame_end_time - frame_start_time)
        # frame_periods.append(frame_taking_ms)
        #
        # if frame_counter > 2:
        #     frame_boxes.reverse()
        #     try:
        #         current_frame_axys = frame_boxes[-1] # if no box is detected
        #         changes = []
        #         # current target box
        #         # we want to shoot the nearest target first, with largest area
        #         xs = []
        #         ys = []
        #         area, x_, y_ = sorted(current_frame_axys, key=lambda axy: axy[0], reverse=True)[0]
        #         current_x = x_
        #         current_y = y_
        #
        #         xs.append(x_)
        #         ys.append(y_)
        #         for last_frame_boxes in frame_boxes[1:]:
        #             x_, y_, dist, degree = find_most_similar_box(x_, y_, last_frame_boxes)
        #             xs.append(x_)
        #             ys.append(y_)
        #             changes.append((dist, degree))
        #         avg_dist = np.mean([i[0] for i in changes])
        #         last_degree = degree[-1][-1]
        #         delta_x = avg_dist * np.sin(last_degree)
        #         delta_y = avg_dist * np.cos(last_degree)
        #
        #         pydirectinput.moveTo(int(current_x + delta_x), int(current_y + delta_y))
        #         pydirectinput.click(button='left')
        #
        #         # plt.figure(figsize=(15, 8))
        #         # # [51.09119415283203, 41.88823699951172, 52.86002159118652]
        #         print(changes)
        #         # plt.scatter(xs, ys)
        #         # plt.savefig(f"trace_plot\\{time.time()}.png")
        #         frame_counter = 0
        #         frame_boxes = []
        #         frame_periods = []
        #     except:
        #         print()
        #         pass

        if stream_window:
            cTime = time.time()
            fps = 1 / (cTime - pTime)
            pTime = cTime
            cv2.putText(im0, f"FPS : {int(fps)}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)

            # Stream results
            im0 = annotator.result()
            cv2.imshow('img', im0)
            cv2.waitKey(1)  # 1 millisecond

            if cv2.waitKey(1) == ord('q'):
                break


if __name__ == "__main__":
    run(weights=r'runs/train/img_1280_yolov5l_csgo3/weights/best.pt',  # model.pt path(s)
        top=0,  # top coordinate of game screen, very top is 0
        left=0,  # left coordinate of game screen, very left is 0
        box_width=1920,  # game window width 1176
        box_height=1080,  # game window height 664
        imgsz=(1280, 1280),  # inference size (height, width)
        stream_window=True,  # if show another window for boxes
        conf_thres=0.5,  # confidence threshold
        iou_thres=0.2,  # NMS IOU threshold
        max_det=100,  # maximum detections per image
        device=0,  # cuda device, i.e. 0 or 0,1,2,3 or cpu
        classes=[1],  # filter` by class: --class 0, or --class 0 2 3
        agnostic_nms=False,  # class-agnostic NMS
        line_thickness=3,  # bounding box thickness (pixels)
        hide_labels=False,  # hide labels
        hide_conf=False,  # hide confidences
        half=False,  # use FP16 half-precision inference
        dnn=False,
        take_move=True)


