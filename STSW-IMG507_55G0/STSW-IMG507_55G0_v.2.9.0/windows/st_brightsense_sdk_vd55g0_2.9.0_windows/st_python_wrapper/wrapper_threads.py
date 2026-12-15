from __future__ import annotations
import time
import numpy as np
from threading import Thread, Event, Condition, Lock
from collections import deque
from typing import Any, Deque, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    # Avoid circular imports for type hints
    from st_python_wrapper.st_image_sensor_python_wrapper_threaded import SensorDllThreaded as SensorDll

Metadata = dict
DecodedFrame = Tuple[Metadata, np.ndarray]
ProcessedFrame = Tuple[Any, ...]


class FrameGrabberThread(Thread):
    def __init__(self, sensor_dll: SensorDll, wait_delay: float = 0.001):
        Thread.__init__(self, name='frameGrabberThread')
        self._sensor_dll: SensorDll = sensor_dll
        self.wait_delay = wait_delay
        self.daemon = True  # Allow main to exit even if still running.
        self.paused = False  # Start out paused.
        self.state = Condition()
        self._stop_event = Event()
        self._grab_times: Deque[float] = deque(maxlen=100)
        self._lock = Lock()
        self.__mode__ = 'live'
        self.__is_paused__ = False

    @property
    def mode(self) -> str:
        return self.__mode__

    @mode.setter
    def mode(self, value: str) -> None:
        assert value.lower() in ['live', 'store'], "Mode should be 'live' or 'store'"
        self.__mode__ = value.lower()

    @property
    def avg_grab_time(self) -> float:
        if self._grab_times:
            return sum(self._grab_times) / len(self._grab_times)
        return 0.0

    @property
    def is_paused(self) -> bool:
        return self.__is_paused__

    def resume(self) -> None:
        with self.state:
            self.__is_paused__ = False
            self.paused = False
            self.state.notify()  # Unblock self if waiting.

    def pause(self) -> None:
        with self.state:
            self.paused = True  # Block self.
            self.state.notify()  # Unblock self if waiting.

    def stop(self) -> None:
        self._stop_event.set()
        with self.state:
            self.state.notify()  # Unblock self if waiting.

    def stopped(self) -> bool:
        return self._stop_event.is_set()

    def run(self) -> None:
        self.resume()
        error = False
        while not self.stopped():
            with self.state:
                if self.paused or not self._sensor_dll:
                    self.__is_paused__ = True
                    self.state.wait()  # Block execution until notified.
                    continue  # Go back to the top of the loop after being notified
            self.__is_paused__ = False
            try:
                if self.__mode__ == 'live' or not self._sensor_dll.fifo_full_grab:
                    try:
                        t0 = time.time()
                        with self._lock:
                            self._sensor_dll.fifo_raw_frame_push((self._sensor_dll.get_raw_image(), t0))
                        t1 = time.time()
                        self._grab_times.append(t1 - t0)
                    except Exception as e:
                        print("FrameGrabberThread Exception: {}".format(e))
                        self.pause()
                    error = False
            except Exception as exc:
                if not error:
                    print("FrameGrabberThread: Error in main loop: {}".format(exc))
                    error = True
                    self.pause()
            time.sleep(self.wait_delay)  # Prevent busy-waiting

class DecoderThread(Thread):
    def __init__(self, sensor_dll: SensorDll, wait_delay: float = 0.001):
        Thread.__init__(self, name='DecoderThread')
        self._sensor_dll: SensorDll = sensor_dll
        self.wait_delay = wait_delay
        self.daemon = True  # Allow main to exit even if still running.
        self.paused = False  # Start out paused.
        self.state = Condition()
        self._stop_event = Event()
        self._decode_times: Deque[float] = deque(maxlen=100)
        self._lock = Lock()

    @property
    def avg_decode_time(self) -> float:
        if self._decode_times:
            return sum(self._decode_times) / len(self._decode_times)
        return 0.0

    def resume(self) -> None:
        with self.state:
            self.paused = False
            self.state.notify()  # Unblock self if waiting.

    def pause(self) -> None:
        with self.state:
            self.paused = True  # Block self.
            self.state.notify()  # Unblock self if waiting.

    def stop(self) -> None:
        self._stop_event.set()
        with self.state:
            self.state.notify()  # Unblock self if waiting.

    def stopped(self) -> bool:
        return self._stop_event.is_set()

    def run(self) -> None:
        self.resume()
        error = False
        while not self.stopped():
            with self.state:
                if self.paused or not self._sensor_dll:
                    self.state.wait()
                    continue
            try:
                if self._sensor_dll.fifo_len_grab > 0:
                    with self._lock:
                        timestamp = None
                        raw_image = self._sensor_dll.fifo_raw_frame_pull()
                        if isinstance(raw_image, tuple):
                            timestamp = raw_image[1] if len(raw_image) > 1 else None
                            raw_image = raw_image[0]
                    t0 = time.time()
                    metadata, image = getattr(
                        self._sensor_dll.decoder,
                        'decode_frame',
                        getattr(self._sensor_dll, '_frame_decoding_function', lambda x, w=None: (dict(), x))
                    )(raw_image)
                    if metadata != 0:
                        metadata.update({'timestamp': timestamp})
                        with self._lock:
                            self._sensor_dll.fifo_decoded_frame_push((metadata, image))
                        t1 = time.time()
                        self._decode_times.append(t1 - t0)
                error = False
            except Exception as exc:
                if not error:
                    print("DecoderThread: Error in main loop: {}".format(exc))
                    error = True
            time.sleep(self.wait_delay)

class PostProcessThread(Thread):
    def __init__(self, sensor_dll: SensorDll, wait_delay: float = 0.001):
        Thread.__init__(self, name='PostProcessThread')
        self._sensor_dll: SensorDll = sensor_dll
        self.wait_delay = wait_delay
        self.daemon = True  # Allow main to exit even if still running.
        self.paused = False  # Start out paused.
        self.state = Condition()
        self._stop_event = Event()
        self._postprocess_times: Deque[float] = deque(maxlen=100)
        self._lock = Lock()

    @property
    def avg_postprocess_time(self) -> float:
        if self._postprocess_times:
            return sum(self._postprocess_times) / len(self._postprocess_times)
        return 0.0

    def resume(self) -> None:
        with self.state:
            self.paused = False
            self.state.notify()  # Unblock self if waiting.

    def pause(self) -> None:
        with self.state:
            self.paused = True  # Block self.
            self.state.notify()  # Unblock self if waiting.

    def stop(self) -> None:
        self._stop_event.set()
        with self.state:
            self.state.notify()  # Unblock self if waiting.

    def stopped(self) -> bool:
        return self._stop_event.is_set()

    def run(self) -> None:
        self.resume()
        error = False
        while not self.stopped():
            with self.state:
                if self.paused or not self._sensor_dll:
                    self.state.wait()
                    continue
            try:
                if self._sensor_dll.fifo_len_decode > 0:
                    with self._lock:
                        metadata, image = self._sensor_dll.fifo_decoded_frame_pull()
                    t0 = time.time()
                    output = getattr(self._sensor_dll.post_processor, 'run', lambda image, metadata: (metadata, image))(image, metadata)
                    with self._lock:
                        self._sensor_dll.fifo_processed_frame_push(output)
                    t1 = time.time()
                    self._postprocess_times.append(t1 - t0)
                error = False
            except Exception as exc:
                if not error:
                    print("PostProcessThread: Error in main loop: {}".format(exc))
                    error = True
            time.sleep(self.wait_delay)  # Prevent busy-waiting
