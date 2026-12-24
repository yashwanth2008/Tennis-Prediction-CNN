from ultralytics import YOLO
model=YOLO('yolov8x')
# result=model.predict('input_video.mp4',conf=0.2, save=True)
result=model.track('input_video.mp4',conf=0.2, save=True)
# print(result)
# for box in result[0].boxes:
#     print(box)