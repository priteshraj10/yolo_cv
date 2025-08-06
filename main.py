import os

# Set the backend to internal
os.environ["PAFY_BACKEND"] = "internal"

from detector import ObjectDetection

# usage: python main.py

if __name__ == "__main__":
    
    # Set the video_url to the local video file path
    video_url = "./testing.mp4"  # Ensure this path is correct
    
    # Create a new object and execute.
    object_detection = ObjectDetection()
    object_detection.detect(video_url=video_url)