import torch
import numpy as np
import cv2
import pafy
import random
import os
import uuid
from time import time
from ultralytics import YOLO
import norfair
from norfair import Detection, Tracker

class ObjectDetection:
    """
    Class implements Yolo8x model to make inferences and tracking on a video using OpenCV.
    """

    CONFIDENCE_THRESHOLD = 0.6
    DISTANCE_THRESHOLD = 30
    OUTPUT_VIDEO_FORMAT = "Output_Video.avi"

    def __init__(self, out_file=OUTPUT_VIDEO_FORMAT):
        """
        Initializes the class with output file.
        :param out_file: A valid output file name.
        """
        self.model = self.load_model()
        self.classes = self.model.names
        self.class_colors = self.bbox_class_colors()
        self.tracker = Tracker(distance_function="euclidean", distance_threshold=self.DISTANCE_THRESHOLD)
        self.out_file = f"{str(uuid.uuid4()).split('-')[0]}_{out_file}"
        self.rm_output_file()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def rm_output_file(self):
        """Removes the output file if it exists."""
        if os.path.exists(self.out_file):
            os.remove(self.out_file)

    def get_video_from_url(self, url):
        """
        Creates a new video streaming object to extract video frame by frame.
        :param url: URL or local file path of the video.
        :return: OpenCV video capture object.
        """
        if os.path.isfile(url):
            return cv2.VideoCapture(url)
        else:
            play = pafy.new(url).streams[-1]
            assert play is not None, "Failed to retrieve video stream."
            return cv2.VideoCapture(play.url)

    def load_model(self):
        """Loads Yolov8x model from PyTorch hub."""
        return YOLO('yolov8x.pt')

    def score_frame(self, frame):
        """
        Scores a single frame using the YOLO model.
        :param frame: Input frame in numpy format.
        :return: Results of the model inference.
        """
        self.model.to(self.device)
        results = self.model([frame])
        return results

    def class_to_label(self, x):
        """Returns the corresponding string label for a given numeric label."""
        return self.classes[int(x)]

    def bbox_class_colors(self):
        """Creates a dict with random BGR colors for each class name."""
        return {name: (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)) for name in self.classes}

    def tracking(self, results, frame):
        """
        Tracks detected objects in the frame.
        :param results: Detection results from the YOLO model.
        :param frame: The current video frame.
        :return: Frame with tracked objects.
        """
        detections_as_xywh = results[0].boxes.data
        norfair_detections = []

        for detection_as_xywh in detections_as_xywh:
            centroid = np.array([detection_as_xywh[0].item(), detection_as_xywh[1].item()])
            scores = np.array([detection_as_xywh[4].item()])
            norfair_detections.append(Detection(points=centroid, scores=scores, label=self.class_to_label(detection_as_xywh[-1].item())))

        tracked_objects = self.tracker.update(detections=norfair_detections)
        norfair.draw_points(frame, tracked_objects)
        return frame

    def plot_boxes(self, results, frame):
        """
        Plots bounding boxes and labels on the frame.
        :param results: Detection results.
        :param frame: The current video frame.
        :return: Frame with bounding boxes and labels.
        """
        # Access the boxes directly from the results
        boxes = results[0].boxes  # Get the boxes from the first result

        for box in boxes.data:  # Iterate over the detected boxes
            confidence = box[4].item()  # Confidence score
            class_id = int(box[5].item())  # Class ID
            label = self.class_to_label(class_id)  # Get label from class ID

            if class_id in [32, 33]:  # Example class IDs for sports balls
                xmin, ymin, xmax, ymax = map(int, box[:4])  # Get bounding box coordinates
                bgr = self.class_colors[class_id]
                cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), bgr, 1)
                cv2.putText(frame, f"{label} {confidence:.2f}", (xmin, ymin - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.5, bgr, 3)

        return frame

    def detect(self, video_url):
        """
        Runs the detection loop on the video.
        :param video_url: URL or local path of the video.
        """
        player = cv2.VideoCapture(video_url)

        x_shape = int(player.get(cv2.CAP_PROP_FRAME_WIDTH))
        y_shape = int(player.get(cv2.CAP_PROP_FRAME_HEIGHT))

        four_cc = cv2.VideoWriter_fourcc(*"MJPG")
        out = cv2.VideoWriter(self.out_file, four_cc, 20, (x_shape, y_shape))

        while player.isOpened():
            start_time = time()
            ret, frame = player.read()

            if not ret:
                break

            results = self.score_frame(frame)
            frame = self.tracking(results, frame)
            frame = self.plot_boxes(results, frame)

            end_time = time()
            fps = 1 / np.round(end_time - start_time, 3)
            print(f"Frames Per Second : {fps}")
            out.write(frame)
            cv2.imshow("Object Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        player.release()
        out.release()
        cv2.destroyAllWindows()

    