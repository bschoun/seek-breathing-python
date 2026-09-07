#!/usr/bin/env python3

import time
import numpy as np
from common import *
import cv2
from seekcamera import (
    SeekCameraIOType,
    SeekCameraManager,
    SeekCameraManagerEvent,
    SeekCameraFrameFormat,
    SeekCameraShutterMode,
)

width = 320
height = 240
recording_seconds = 120
countdown_seconds = 5
inhale_exhale_duration = 5

# Start with inhaling
exhale = False
frame = None

def on_frame(camera, camera_frame, _user_data):
    """Async callback fired whenever a new frame is available.

    Parameters
    ----------
    camera: SeekCamera
        Reference to the camera for which the new frame is available.
    camera_frame: SeekCameraFrame
        Reference to the class encapsulating the new frame (potentially
        in multiple formats).
    file: TextIOWrapper
        User defined data passed to the callback. This can be anything
        but in this case it is a reference to the open CSV file to which
        to log data.
    """
    # Get the frame
    global frame
    seek_frame = camera_frame.thermography_float
    frame = seek_frame.data.copy()
    _user_data[0] = frame
    

def on_event(camera, event_type, event_status, _user_data):
    """Async callback fired whenever a camera event occurs.

    Parameters
    ----------
    camera: SeekCamera
        Reference to the camera on which an event occurred.
    event_type: SeekCameraManagerEvent
        Enumerated type indicating the type of event that occurred.
    event_status: Optional[SeekCameraError]
        Optional exception type. It will be a non-None derived instance of
        SeekCameraError if the event_type is SeekCameraManagerEvent.ERROR.
    _user_data: None
        User defined data passed to the callback. This can be anything
        but in this case it is None.
    """
    print("{}: {}".format(str(event_type), camera.chipid))

    if event_type == SeekCameraManagerEvent.CONNECT:
        # Start streaming data and provide a custom callback to be called
        # every time a new frame is received.

        #Set up manual triggering
        #camera.shutter_mode(SeekCameraShutterMode.AUTO)
        #camera.shutter_trigger()

        # When there's a frame available, run on_frame()
        camera.register_frame_available_callback(on_frame, _user_data)

        # Start the capture session
        camera.capture_session_start(SeekCameraFrameFormat.THERMOGRAPHY_FLOAT)

    elif event_type == SeekCameraManagerEvent.DISCONNECT:
        camera.capture_session_stop()

    elif event_type == SeekCameraManagerEvent.ERROR:
        print("{}: {}".format(str(event_status), camera.chipid))

    elif event_type == SeekCameraManagerEvent.READY_TO_PAIR:
        return


def main():

    # Connect to camera, start collecting frames
    with SeekCameraManager(SeekCameraIOType.USB) as manager:

        global frame

        # Start listening for events.
        manager.register_event_callback(on_event, [frame])

        mask = get_mask("mask.jpg")

        while True:

            if frame is not None:

                # 2. Define text properties
                #text = "Hello, OpenCV!"
                coordinates = (50, 100)      # (X, Y) pixel position of the bottom-left corner of the text
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.5             # Size multiplier
                color = (0, 255, 0)          # BGR format (Green in this case)
                thickness = 2                # Line thickness in pixels
                line_type = cv2.LINE_AA      # Anti-aliased line for smoother text rendering
                
                max = np.max(frame)#[np.where(mask==255)])
                min = np.min(frame)#[np.where(mask==255)])

                text = f"Min: {min:.2f} Max: {max:.2f}"
                f = scale_image(frame, 20, 30)
                #f = cv2.bitwise_and(f, f, mask=mask)
                # Display the resulting frame in a window named 'Camera Feed'
                
                # 3. Apply the text onto the image
                cv2.putText(f, text, coordinates, font, font_scale, color, thickness, line_type)

                cv2.imshow('Camera Feed', f)

            # Stop the loop if the 'q' key is pressed
            if cv2.waitKey(1) == ord('q'):
                break

if __name__ == "__main__":

    main()
