This document is the user manual of the Imaging Software Development Kit for ST image sensor.
The aim of this document is to provide clarification and example on how to use the IMG_SDK.

It is intended that this document does not cover image sensor configuration to avoid repetition with their respective user manuals.

With the IMG_SDK, you can start an EVK on your own and run it.
The examples provided in this document are based on VD55G1 image sensor.
Same logics are applied to other sensors.

## Requirements

- **Software**
  - Windows (10+) or Linux (Ubuntu 20.04+)
  - Python 3.10+
    - python -m pip install -r .\python_requirements.txt
  - Main EVK board drivers
    - Kits based on CX3:
      - Windows [InstallCx3Driver.exe](InstallCx3Driver.exe)
      - Linux [50-cx3.rules](50-cx3.rules)
        ``` cmd
        cp ./50-cx3.rules /etc/udev/rules.d/
        sudo udevadm control --reload
        ```
    - Kits based on Ultra96:
      - Windows [gpz-v4.8b2win.zip](gpz-v4.8b2win.zip), use GPZ-installer.exe to install the drivers
      - Linux [gpz-v4.8b2lnx.tgz](gpz-v4.8b2lnx.tgz), use GPZ-installer.sh to install the drivers
- **Hardware**
  - Main EVK board
  - USB cable (3.1)

## Package

The SDK package is provided has a zip file with the following name structure:
- st_product-range_sdk_sensor-name_major.minor.bugfix_os.zip
- Ex: ```st_brightsense_sdk_vd55g1_1.0.0_windows.zip```

### Files
The package includes different files:
- Shared package with python wrapper and tools
  - Python wrapper loading the sensor library
    - [st_image_sensor_python_wrapper.py](st_python_wrapper/st_image_sensor_python_wrapper.py): Standard wrapper to control the sensor and start the stream. Allows to 
      capture, decode and process frames in the main thread. It is the recommended wrapper for basic use cases and when 
      using small image size.
    - [st_image_sensor_python_wrapper_threaded.py](st_python_wrapper/st_image_sensor_python_wrapper_threaded.py): Advanced wrapper to control the sensor and start the stream 
      using dedicated threads to capture, decode and process frames in background. Allows to have a smoother stream and 
      better live viewing performance when using large image size.
    - [wrapper_threads.py](st_python_wrapper/wrapper_threads.py): The threads of the threaded wrapper.
  - Python class to help the live display of images [smart_imshow_pygame.py](st_python_wrapper/smart_imshow_pygame.py)
- Sensor dedicated python package with:
  - Libraries to control the Cx3 or Ultra96 (Used by the sensor Library)
  - Sensor library to control the sensor (with the associated header file)
  - Decoder functions or classes to decode the raw MIPI output into images (ie: `vd55g1_frame_decoding.py`)
  - Optionally tools and post-processing functions or classes to process the decoded images (demosaic, color 
    correction, etc. ie: `vx1943_post_process.py`)
  - Aliases to sensor constants as register addresses or LUT (ie: `vd55g1_constants.py`)
- Basic Python examples to start the stream and display it:
  - Ex: ```python vd55g1_example_open_cv.py```
      1. Init the board
      2. Set the sensor configuration (Sensor specific)
      3. Start the stream 
      4. Init live viewer window 
      5. Loop on frames
      6. Show frames
    
    Other files are other examples of sensor configuration or use cases.