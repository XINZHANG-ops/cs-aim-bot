# First Person Shooting Aim Bot
## Download data from:
https://drive.google.com/drive/folders/1JCYkUBvzUBRMwTqYDHAz953QHxpLfy4S?usp=drive_link

Based on Yolov5  
https://pytorch.org/hub/ultralytics_yolov5/#:~:text=YOLOv5%20%F0%9F%9A%80%20is%20a%20family,size


## Instruction

### Cuda and GPU
First test for cuda and GPU
```python
import torch
torch.cuda.is_available()
torch.cuda.device_count()
```

If no GPU or Cuda Detected  
Run this
```python
conda install pytorch torchvision torchaudio cudatoolkit=11.3 -c pytorch
```
or checkout this post:
```commandline
https://stackoverflow.com/questions/57238344/i-have-a-gpu-and-cuda-installed-in-windows-10-but-pytorchs-torch-cuda-is-availa
```


### Train your own
Train with command
```python
python train.py --img 800 --batch 4 --epochs 60 --data pascal.yaml --weights yolov5s.pt --name img_800_yolov5s

# add resume to resume from previous training session
python train.py --img 800 --batch 4 --epochs 60 --data pascal.yaml --weights yolov5s.pt --name img_800_yolov5s --resume
```
yaml file is at:
```commandline
FirstPersonAimBot\data
```

trained models are at:
```commandline
C:\Users\admin\CondaProjects\FirstPersonAimBot\runs\train
```


### Detect screen
First modify parameters in:
```python
detect_screen.py
```
Change to yours
```python
if __name__ == "__main__":
    run(weights=r'runs/train/img_800_yolov5l_csgo/weights/best.pt',  # model.pt path(s)
        top=0,  # top coordinate of game screen, very top is 0
        left=0,  # left coordinate of game screen, very left is 0
        box_width=1176,  # game window width
        box_height=664,  # game window he
        imgsz=(800, 800),  # inference size (height, width)
        stream_window=False,  # if show another window for boxes
        conf_thres=0.5,  # confidence threshold
        iou_thres=0.2,  # NMS IOU threshold
        max_det=100,  # maximum detections per image
        device=0,  # cuda device, i.e. 0 or 0,1,2,3 or cpu
        classes=[0],  # filter by class: --class 0, or --class 0 2 3
        agnostic_nms=False,  # class-agnostic NMS
        line_thickness=3,  # bounding box thickness (pixels)
        hide_labels=False,  # hide labels
        hide_conf=False,  # hide confidences
        half=False,  # use FP16 half-precision inference
        dnn=False)

```

Then run this:
```python
python detect_screen.py
```


# Very important notes:
1. Please run the game in windowed mode, and the size of the window is your ```box_width``` and ```box_height``` parameters.
2. Put the game window top left to the monitor top left, otherwise you need to modify the ```top``` and ```left``` parameters.
3. In shooting games, there is a mouse setting in options called ```Raw Input```, need to turn this off to work. If turned on, the mouse will always point down for some reason