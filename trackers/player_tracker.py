from ultralytics import YOLO

class PlayerTracker:
    def __init__(self,model_path):
        self.model = YOLO(model_path)

    def dectect_frames(self, frames):
        player_detection = []

        for frame in frames:
            palyer_dict= self.dectect_frames(frame)
            player_detection.append(palyer_dict)

    def detect_frame(self, frame):
        results = self.model.track(frame, persist=True)[0]  # to remember the track before
        id_name_dict = results.name

        palyer_dict = []
        for box in results.boxes:
            track_id = int(box.id.tolist()[0])
            result = box.xyxy.tolist()[0]
            object_cls_id = box.clas.tolist()[0]

            object_cls_name = id_name_dict[object_cls_id]
            if(object_cls_name == "person"):
                palyer_dict[track_id] = result
        return palyer_dict

    def draw_bboxxes