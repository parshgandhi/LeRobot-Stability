import time, inspect, ctypes
import numpy as np
from threading import Lock
from collections import deque
from typing import Any, Callable, Deque, List, Optional, Tuple, Union
from st_python_wrapper.wrapper_threads import FrameGrabberThread, DecoderThread, PostProcessThread
from st_python_wrapper.st_image_sensor_python_wrapper import SensorDll

# Type declarations for hinting and clarity.
Metadata = dict
DecodedFrame = Tuple[Metadata, np.ndarray]
# Processed frames may carry metadata, image, and optional extra payloads from post-processors.
ProcessedFrame = Tuple[Any, ...]
FrameDecoderCallable = Callable[[np.ndarray, Optional[int]], DecodedFrame]
PostProcessorCallable = Callable[[np.ndarray, Metadata], ProcessedFrame]


class SensorDllThreaded(SensorDll):
    def __init__(self, lib_path: str, frame_decoder: Optional[Union[type, FrameDecoderCallable]] = None,
                 frame_decode_function: Optional[Union[type, FrameDecoderCallable]] = None,
                 i2c_address: int = 0x20, board_id: int = -1,
                 post_processor: Optional[Union[type, PostProcessorCallable]] = None, name: Optional[str] = None,
                 deserializer_i2c_address: Optional[int] = None,
                 serializer_i2c_address: Optional[Union[int, List[int], Tuple[int, ...]]] = None,
                 device_argv: Union[str, List[str], Tuple[str, ...]] = "I2C_ADAPTER_ID=1",
                 deserializer_argv: str = "I2C_ADAPTER_ID=0",
                 serializer_argv: Union[str, List[str], Tuple[str, ...]] = "I2C_ADAPTER_ID=0") -> None:
        super().__init__(lib_path, frame_decode_function=None, i2c_address=i2c_address, board_id=board_id,
                         name=name, deserializer_i2c_address=deserializer_i2c_address,
                         serializer_i2c_address=serializer_i2c_address, device_argv=device_argv,
                         deserializer_argv=deserializer_argv, serializer_argv=serializer_argv)
        if frame_decoder is not None and frame_decode_function is not None:
            raise ValueError("Use either frame_decoder or frame_decode_function, not both.")
        self.decoder = frame_decoder if frame_decoder is not None else frame_decode_function
        self.post_processor = post_processor
        self.thread_grabber = None
        self.thread_decoder = None
        self.thread_post_processor = None
        self._raw_frame_fifo: Deque[np.ndarray] = deque(maxlen=5)
        self._decoded_frame_fifo: Deque[DecodedFrame] = deque(maxlen=5)
        self._processed_frame_fifo: Deque[ProcessedFrame] = deque(maxlen=5)
        self._frame_decoding_function: Optional[FrameDecoderCallable] = None
        self._lock = Lock()
        self.__fifo_mode__ = 'live'

    @property
    def fifo_mode(self) -> str:
        """Get the mode of the FIFO used between threads."""
        return self.__fifo_mode__

    @fifo_mode.setter
    def fifo_mode(self, value: str) -> None:
        """Set the mode of the FIFO used between threads.
        value: 'live' to continuously grab frames, 'store' to fill the FIFO and stop when full."""
        assert value.lower() in ['live', 'store'], "Mode should be 'live' or 'store'"
        self.__fifo_mode__ = value.lower()
        if self.thread_grabber is not None:
            self.thread_grabber.mode = self.__fifo_mode__

    @property
    def fifo_size(self) -> int:
        """Get the size of the FIFOs used between threads."""
        return getattr(self._raw_frame_fifo, 'maxlen', 0)

    @fifo_size.setter
    def fifo_size(self, size: int) -> None:
        """Set the size of the FIFOs used between threads.
        size: Number of frames to be stored in the FIFOs."""
        threads = [self.thread_grabber, self.thread_decoder, self.thread_post_processor]
        paused_states = [(thread, getattr(thread, 'paused', False)) for thread in threads if thread is not None]
        for thread, _ in paused_states:
            thread.pause()
        self._raw_frame_fifo = deque(maxlen=size)
        self._decoded_frame_fifo = deque(maxlen=size)
        self._processed_frame_fifo = deque(maxlen=size)
        for thread, was_paused in paused_states:
            if not was_paused:
                thread.resume()

    @property
    def fifo_len_grab(self) -> int:
        """Get the number of raw frames in the FIFO."""
        return len(self._raw_frame_fifo)

    @property
    def fifo_len_decode(self) -> int:
        """Get the number of decoded frames in the FIFO."""
        return len(self._decoded_frame_fifo)

    @property
    def fifo_len_process(self) -> int:
        """Get the number of processed frames in the FIFO."""
        return len(self._processed_frame_fifo)

    @property
    def fifo_full_grab(self) -> bool:
        """Check if the raw frame FIFO is full."""
        return len(self._raw_frame_fifo) == self._raw_frame_fifo.maxlen

    @property
    def fifo_full_decode(self) -> bool:
        """Check if the decoded frame FIFO is full."""
        return len(self._decoded_frame_fifo) == self._decoded_frame_fifo.maxlen

    @property
    def fifo_full_process(self) -> bool:
        """Check if the processed frame FIFO is full."""
        return len(self._processed_frame_fifo) == self._processed_frame_fifo.maxlen

    def fifo_raw_frame_push(self, frame) -> None:
        """Push a raw frame to the FIFO."""
        self._raw_frame_fifo.append(frame)

    def fifo_decoded_frame_push(self, frame: DecodedFrame) -> None:
        """Push a decoded frame to the FIFO."""
        self._decoded_frame_fifo.append(frame)

    def fifo_processed_frame_push(self, frame: ProcessedFrame) -> None:
        """Push a processed frame to the FIFO."""
        self._processed_frame_fifo.append(frame)

    def fifo_raw_frame_pull(self) -> np.ndarray:
        """Get the oldest raw frame from the FIFO."""
        return self._raw_frame_fifo.popleft()

    def fifo_decoded_frame_pull(self) -> DecodedFrame:
        """Get the oldest decoded frame from the FIFO."""
        return self._decoded_frame_fifo.popleft()

    def fifo_processed_frame_pull(self) -> ProcessedFrame:
        """Get the oldest processed frame from the FIFO."""
        return self._processed_frame_fifo.popleft()

    def init_threads(self, wait_delay: float = 0.001) -> None:
        """Initialize and start the frame grabber, decoder, and optional post-processor threads.
        wait_delay: Time in seconds to wait between each loop iteration in the threads. Higher values reduce CPU usage
        but increase latency. Default is 1 millisecond.
        """
        self.thread_grabber = FrameGrabberThread(self, wait_delay=wait_delay)
        self.thread_grabber.start()
        self.thread_decoder = DecoderThread(self, wait_delay=wait_delay)
        self.thread_decoder.start()
        if self.post_processor is not None:
            self.thread_post_processor = PostProcessThread(self, wait_delay=wait_delay)
            self.thread_post_processor.start()

    def configure_decoder(self) -> None:
        """Configure the frame decoder and post-processor.
        Checks if the decoder and post-processor are classes or instances, and initializes them accordingly."""
        if inspect.isclass(self.decoder):
            self.decoder = self.decoder(self)
        elif hasattr(self.decoder, 'decode_frame'):
            if getattr(self.decoder, '_sensor_dll', None) == self:
                getattr(self.decoder, 'decoder_update', lambda: None)()
            else:
                getattr(self.decoder, 'decoder_init', lambda sensor_dll: None)(self)
        elif callable(self.decoder):
            self._frame_decode_function = self.decoder
            self._frame_decoding_function = self.decoder
            self.decoder = None
        else:
            raise RuntimeError("No decoder class or function provided.")
        if self.decoder is not None:
            self._frame_decode_function = self.decoder.decode_frame
            self._frame_decoding_function = self.decoder.decode_frame
        if getattr(self.post_processor, 'sensor_dll', None) == self:
            getattr(self.post_processor, 'post_processor_init', lambda: None)()
        elif inspect.isclass(self.post_processor):
            self.post_processor = self.post_processor(self)

    def start_stream(self, i2c_address=None, argv=None) -> None:
        if i2c_address is not None or argv is not None:
            self.select_device(i2c_address, argv)
        if self.thread_grabber is not None and self.thread_grabber.is_alive():
            self.thread_grabber.resume()
            time.sleep(0.5)
        self._sensor_dll.start_stream(self.board_id)

    def stop_stream(self, i2c_address=None, argv=None) -> None:
        if i2c_address is not None or argv is not None:
            self.select_device(i2c_address, argv)
        if self.thread_grabber is not None and self.thread_grabber.is_alive():
            self.thread_grabber.pause()
            loop = 0
            while not self.thread_grabber.is_paused and loop < 200:
                time.sleep(0.01)
                loop += 1
        self._sensor_dll.stop_stream(self.board_id)

    def deinit_board(self) -> None:
        threads = (self.thread_grabber, self.thread_decoder, self.thread_post_processor)
        for thread in threads:
            if thread is not None and thread.is_alive():
                thread.stop()
        for thread in threads:
            if thread is not None and thread.is_alive():
                thread.join()
        self._sensor_dll.deinit_board(self.board_id)

    def get_n_images(self, num_images: int, grab_first_frame: bool = False, lane_number: Optional[int] = None,
                     data_rate_mbps: Optional[int] = None, width: Optional[int] = None,
                     height: Optional[int] = None, bit_per_pixel: Optional[int] = None,
                     pixel_clock_hz: Optional[int] = None) -> List[ProcessedFrame]:
        """Store a number of images into the FIFO and return them as a list.
        If grab_first_frame is True, the CSI receiver will be reconfigured before grabbing the frames, requiring
        the remaining arguments to be provided.
        num_images: Number of images to store.
        grab_first_frame: If True, reconfigure the CSI receiver before grabbing frames.
        lane_number: Number of CSI lanes.
        data_rate_mbps: Data rate in Mbps.
        width: Image width in pixels.
        height: Image height in pixels.
        bit_per_pixel: Bits per pixel.
        pixel_clock_hz: Pixel clock in Hz.
        Returns: List of stored metadata and images [(metadata0, image0), (metadata1, image1), ...].
        """
        assert self.thread_grabber is not None and self.thread_grabber.is_alive(), "Grabber thread is not running"
        # Pause active threads while we reconfigure FIFOs.
        self.thread_grabber.pause()
        if self.thread_decoder is not None:
            self.thread_decoder.pause()
        if self.thread_post_processor is not None:
            self.thread_post_processor.pause()
        restore_fifo_mode = False
        restore_fifo_size = self.fifo_size
        if self.fifo_mode == 'live':
            restore_fifo_mode = True
            self.fifo_mode = 'store'  # Tells the grabber thread to fill the FIFO and stop when full.
        self.fifo_size = num_images
        try:
            if grab_first_frame:
                assert None not in [lane_number, data_rate_mbps, width, height, bit_per_pixel, pixel_clock_hz], \
                    "All parameters must be provided to reconfigure the CSI receiver."
                self.stop_stream()
                self.reconfigure_csi_receiver(lane_number, data_rate_mbps, width, height, bit_per_pixel,
                                              pixel_clock_hz)
                self.thread_grabber.resume()
                self.start_stream()
            else:
                self.thread_grabber.resume()
            loop = 0
            fifo_len = 0
            while not self.fifo_full_grab:
                time.sleep(0.01)
                loop += 1
                if self.fifo_len_grab > fifo_len:
                    fifo_len = self.fifo_len_grab
                    loop = 0
                if loop > 500:
                    raise TimeoutError("Timeout waiting for raw frames, please check the device is streaming.")
            self.thread_grabber.pause()
            if self.thread_decoder is not None:
                self.thread_decoder.resume()
            if self.thread_post_processor is not None:
                self.thread_post_processor.resume()
            loop = 0
            fifo_len = 0
            while not self.fifo_full_process:
                time.sleep(0.01)
                loop += 1
                if self.fifo_len_process > fifo_len:
                    fifo_len = self.fifo_len_process
                    loop = 0
                if loop > 500:
                    raise TimeoutError("Timeout waiting for processed frames.")
            output = list(self._processed_frame_fifo)
            self.thread_grabber.resume()
            return output
        finally:
            if restore_fifo_mode:
                self.fifo_mode = 'live'
            self.fifo_size = restore_fifo_size

    def get_image(self, width: Optional[int] = None) -> ProcessedFrame:
        """Get image from the frame grabber and decoder threads"""
        if self.thread_decoder is not None and self.thread_decoder.is_alive() and not getattr(self.thread_grabber, 'paused', False):
            start_time = time.time()
            while 0 == (self.fifo_len_process if self.thread_post_processor is not None else self.fifo_len_decode):
                if time.time() - start_time > 5:
                    raise TimeoutError("Timeout waiting for processed frame.")
                time.sleep(0.001)
            if self.thread_post_processor is not None and self.thread_post_processor.is_alive() and not self.thread_post_processor.paused:
                return self.fifo_processed_frame_pull()
            else:
                return self.fifo_decoded_frame_pull()
        elif self.decoder is not None or self._frame_decoding_function is not None:
            # Synchronous grab if no decoder thread is running
            raw_frame = self.get_raw_image()
            metadata, image = getattr(self.decoder, 'decode_frame', getattr(self, '_frame_decoding_function', lambda x, w=None: (None, x)))(raw_frame, width)
            if self.post_processor is not None:
                return self.post_processor.run(image, metadata)
            return metadata, image
        else:
            raise RuntimeError("No threads are not initialized or decoder is not configured.")

    def decode_raw_10(self, raw10_data: np.ndarray) -> np.ndarray:
        """Decodes MIPI RAW10 formatted data into 16-bit pixel values.
        The method uses a C++ DLL function for performance.
        raw10_data: numpy array (uint8), flat or 2D.
        Returns: numpy array (uint16) of decoded pixels.
        """
        buf = raw10_data if (raw10_data.dtype == np.uint8 and raw10_data.flags.c_contiguous) else np.ascontiguousarray(raw10_data, dtype=np.uint8)
        flat = buf.ravel()
        n_bytes = flat.size
        n_pixels = (n_bytes // 5) * 4
        out = np.empty(n_pixels, dtype=np.uint16)
        # Call C++ function
        self._sensor_dll.decodeRaw10(
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_size_t(n_bytes),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        )
        # Reshape if input was 2D
        if raw10_data.ndim == 2:
            width = (raw10_data.shape[1] // 5) * 4
            return out.reshape(raw10_data.shape[0], width)
        return out

    def decode_raw_12(self, raw12_data: np.ndarray) -> np.ndarray:
        """Decodes MIPI RAW12 formatted data into 16-bit pixel values.
        The method uses a C++ DLL function for performance.
        raw10_data: numpy array (uint8), flat or 2D.
        Returns: numpy array (uint16) of decoded pixels.
        """
        buf = raw12_data if (raw12_data.dtype == np.uint8 and raw12_data.flags.c_contiguous) else np.ascontiguousarray(raw12_data, dtype=np.uint8)
        flat = buf.ravel()
        n_bytes = flat.size
        n_pixels = (n_bytes // 3) * 2
        out = np.empty(n_pixels, dtype=np.uint16)
        # Call C++ function
        self._sensor_dll.decodeRaw12(
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_size_t(n_bytes),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        )
        # Reshape if input was 2D
        if raw12_data.ndim == 2:
            width = (raw12_data.shape[1] // 3) * 2
            return out.reshape(raw12_data.shape[0], width)
        return out
