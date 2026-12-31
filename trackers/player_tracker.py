from ultralytics import YOLO
import cv2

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

    def draw_bboxxes(self,video_frames, player_detections):
        output_video_frames =[]

        for frame, player_dict in zip(video_frames, player_detections):
            # Draw the boundary boxes
            for track_id, bbox in player_dict.items():
                x1,y1,x2,y2 = bbox
                cv2.putText(frame, f"player id : {track_id}", (int(bbox[0], int(bbox[1]-19))), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                frame = cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            output_video_frames.append(frame)

            return output_video_frames