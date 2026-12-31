from utils import (read_video,save_video)

from trackers import player_tracker
def main():
    input_video_path = "input_video.mp4"
    video_frames = read_video(input_video_path)

    palyer_tracker = palyer_tracker(model_path='yolov8x')
    player_detections = player_tracker.detect_frames(video_frames)

    output_video_frames= player_tracker.draw_bboxes(video_frames, player_detections)

    save_video(video_frames, "output_video/output_video.avi")
if __name__ == "__main__":
    main()