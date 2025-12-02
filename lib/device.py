import cv2
import time
import numpy as np
from typing import Tuple, Optional, Any, Union

# TODO: fix ipcam
# In Python 3, urllib2 is replaced by urllib.request
# import urllib.request
# import base64


class ipCamera:
    """
    Class for handling IP camera connections.
    Currently commented out as it needs to be updated for Python 3.
    """

    def __init__(self, url: str, user: Optional[str] = None, password: Optional[str] = None):
        self.url = url
        # In Python 3, string formatting should use f-strings
        # and encodestring is replaced by encodebytes
        # auth_encoded = base64.encodebytes(f'{user}:{password}'.encode()).decode().strip()

        # self.req = urllib.request.Request(self.url)
        # self.req.add_header('Authorization', f'Basic {auth_encoded}')

    def get_frame(self) -> np.ndarray:
        """
        Get a frame from the IP camera.
        
        Returns:
            np.ndarray: The captured frame
        """
        # response = urllib.request.urlopen(self.req)
        # img_array = np.asarray(bytearray(response.read()), dtype=np.uint8)
        # frame = cv2.imdecode(img_array, 1)
        # return frame
        
        # Placeholder until implementation is fixed
        return np.zeros((480, 640, 3), dtype=np.uint8)


class Camera:
    """
    Class for handling webcam connections.
    """

    def __init__(self, camera: int = 0):
        """
        Initialize the camera.
        
        Args:
            camera: Camera index (default: 0 for the first camera)
        """
        self.cam = cv2.VideoCapture(camera)
        self.valid = self.cam.isOpened()

        if self.valid:
            print(f"[INFO] Camera {camera} opened successfully.")
            ret, frame = self.cam.read()
            if ret:
                self.shape = frame.shape
            else:
                print(f"[WARNING] Camera {camera} opened but could not read frame.")
                self.valid = False
                self.shape = None
        else:
            print(f"[ERROR] Camera {camera} not accessible.")
            self.shape = None

    def get_frame(self) -> np.ndarray:
        """
        Get a frame from the camera.
        
        Returns:
            np.ndarray: The captured frame or an error message frame if camera is not accessible
        """
        if self.valid:
            ret, frame = self.cam.read()
            if ret:
                return frame
            else:
                print("[WARNING] Failed to read frame. Returning black frame.")
        else:
            print("[ERROR] get_frame() called on invalid camera.")

        # Return placeholder frame on failure
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 50
        cv2.putText(frame, "Camera Not Accessible", (50, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        return frame

    def release(self) -> None:
        """
        Release the camera resources.
        """
        if self.cam and self.cam.isOpened():
            self.cam.release()
