from __future__ import annotations
import time, os
import numpy as np
import re

try:
    import pygame
except ImportError:
    raise ImportError("pygame is required for SmartImshow. Please install it.")
try:
    import cv2
except ImportError:
    raise ImportError("opencv-python is required for SmartImshow. Please install it.")
from collections import deque

try:
    from pygame._sdl2 import Window, Renderer, Texture
    _HAS_SDL2 = True
except ImportError:
    _HAS_SDL2 = False


class SmartImshow:
    ESCAPE_KEY = 27
    NO_SELECTION = -1
    SELECTION_ON_GOING = 0
    SELECTION_IS_VALID = 1
    _instance_counter = 0
    _event_queues = {}

    def __init__(self, window_name, info_panel_size=(360, 220)):
        pygame.display.init()
        pygame.font.init()
        if not _HAS_SDL2:
            raise RuntimeError("SmartImshow requires pygame with SDL2 (pygame._sdl2) for multi-window support.")
        SmartImshow._instance_counter += 1
        self._instance_id = SmartImshow._instance_counter
        self.window_name = window_name
        self.info_panel_size = info_panel_size
        self.info_surface = pygame.Surface(info_panel_size)
        self.font = pygame.font.SysFont("Arial", 30)
        self.window = None
        self.renderer = None
        self.window_size = (0, 0)
        self._canvas_surface = None
        self._window_queue_key = None
        self._image_area = (0, 0)
        self._bits_per_pixel = 8
        self._text_color = (255, 255, 255)
        self._roi_color = (60, 180, 230)
        self._background_color = (3, 35, 75)
        self._grid_colors = [[self._roi_color] * 4 for _ in range(4)]
        self._grid_values = [[4 * j + i for i in range(4)] for j in range(4)]
        self._add_grid = False
        self._hide_overlay = False
        self._overlay_text = None
        self._last_key = 0
        self._ctrl = False
        self._shift = False
        self.input_image = None
        self._selection_state = self.NO_SELECTION
        self._button_down = (0, 0)
        self._button_up = (0, 0)
        self._selection_positions = [(0, 0), (0, 0)]
        self._roi_coordinates = (0, 0, 0, 0)
        self._cursor_position = (0, 0)
        self._zoom_factor = -1  # Changed from 1.0 to None to detect first image
        self._previous_zoom_factor = None
        self._zoom_center = (0, 0)
        self._zoom_start_roi = (0, 0)
        self._zoom_end_roi = (0, 0)
        self._zoom_factors = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
        self._hidden_by_user = False
        try:
            display_info = pygame.display.Info()
            self.screen_w, self.screen_h = display_info.current_w, display_info.current_h
        except Exception:
            self.screen_w, self.screen_h = 1920, 1080
        toolbar_h = 80
        toolbar_w = 20
        self.max_w = self.screen_w - toolbar_w
        self.max_h = self.screen_h - toolbar_h

    @property
    def hide_overlay(self):
        return self._hide_overlay

    @hide_overlay.setter
    def hide_overlay(self, value):
        self._hide_overlay = bool(value)

    @property
    def roi_image(self):
        if self.roi_coordinates is None:
            return None
        x1, y1, x2, y2 = self.roi_coordinates
        return self.input_image[y1:y2, x1:x2]

    @property
    def roi_coordinates(self):
        """Returns the roi coordinates as a tuple.
            Returns x0, y0, x1, y1"""
        if self._roi_coordinates == (0, 0, 0, 0):
            return None
        return self._roi_coordinates

    @roi_coordinates.setter
    def roi_coordinates(self, value):
        """Set the roi coordinates as a tuple.
            Expects x0, y0, x1, y1"""
        if not isinstance(value, (tuple, list)) or len(value) != 4:
            raise ValueError("roi_coordinates must be a tuple or list of 4 values: (x0, y0, x1, y1)")
        self._roi_coordinates = value
        x0, y0, x1, y1 = value
        self._selection_positions = self._image_bounds_to_selection(min(x0, x1), min(y0, y1),
                                     max(x0, x1), max(y0, y1))
        self._selection_state = self.SELECTION_IS_VALID

    @property
    def zoom_factor(self) -> float:
        return self._zoom_factor

    @classmethod
    def _pump_events(cls):
        if not cls._event_queues:
            pygame.event.pump()
            return
        events = pygame.event.get()
        if not events:
            return
        active_ids = tuple(cls._event_queues.keys())
        for event in events:
            target = getattr(event, "window", None)
            if target is None:
                targets = active_ids
            else:
                key = getattr(target, "windowid", None)
                if key is None:
                    key = target if isinstance(target, int) else id(target)
                targets = (key,)
            for wid in targets:
                if wid in cls._event_queues:
                    cls._event_queues[wid].append(event)

    def _ensure_window(self, display_size):
        image_w, image_h = display_size
        info_w = 0 if self._hide_overlay else self.info_panel_size[0]
        total_w = image_w + info_w
        total_h = max(image_h, self.info_panel_size[1])
        # --- ADDED: Clamp window size to available screen area ---
        total_w = min(total_w, self.max_w)
        total_h = min(total_h, self.max_h)
        if not self._hide_overlay and self.info_surface.get_size() != (self.info_panel_size[0], total_h):
            self.info_surface = pygame.Surface((self.info_panel_size[0], total_h))
        if self.window is None:
            title = f"{self.window_name}#{self._instance_id}"
            self.window = Window(title, size=(total_w, total_h))
            self.renderer = Renderer(self.window)
            self._window_queue_key = id(self.window)
            SmartImshow._event_queues[self._window_queue_key] = deque()
            # --- Set the icon on the SDL2 window ---
            try:
                icon_path = os.path.join(os.path.dirname(__file__), "st_logo_icon.png")
                icon_surface = pygame.image.load(icon_path)
                # Convert pygame Surface to string buffer for SDL2 window icon
                icon_w, icon_h = icon_surface.get_size()
                icon_data = pygame.image.tostring(icon_surface, "RGBA")
                self.window.set_icon(pygame.image.frombuffer(icon_data, (icon_w, icon_h), "RGBA"))
            except Exception as e:
                print(f"Could not set SDL2 window icon: {e}")
        elif self.window.size != (total_w, total_h):
            self.window.size = (total_w, total_h)
        if self._canvas_surface is None or self._canvas_surface.get_size() != (total_w, total_h):
            self._canvas_surface = pygame.Surface((total_w, total_h))
        self.window_size = (total_w, total_h)

    def _numpy_to_surface(self, image):
        """Convert the numpy image (OpenCV-style BGR) into a pygame Surface as fast as possible."""
        # Fast path: uint8, 3 channels, contiguous, no scaling needed
        if image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3 and image.flags['C_CONTIGUOUS']:
            # BGR to RGB in-place if possible
            arr_rgb = image[..., ::-1]
            if not arr_rgb.flags['C_CONTIGUOUS']:
                arr_rgb = np.ascontiguousarray(arr_rgb)
            height, width = arr_rgb.shape[:2]
            return pygame.image.frombuffer(arr_rgb.data, (width, height), "RGB")
        # Fast grayscale path
        if image.dtype == np.uint8 and (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1)):
            if image.ndim == 3:
                image = image[:, :, 0]
            arr_rgb = np.empty((image.shape[0], image.shape[1], 3), dtype=np.uint8)
            arr_rgb[..., 0] = image
            arr_rgb[..., 1] = image
            arr_rgb[..., 2] = image
            height, width = image.shape[:2]
            return pygame.image.frombuffer(arr_rgb.data, (width, height), "RGB")
        # General path: scale, convert, BGR to RGB
        if image.dtype != np.uint8:
            max_val = float((1 << self._bits_per_pixel) - 1) or float(image.max() or 1)
            image = np.clip(image.astype(np.float32) * (255.0 / max_val), 0, 255).astype(np.uint8)
        if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
            image = np.repeat(image[..., None], 3, axis=2)
        elif image.ndim == 3 and image.shape[2] > 3:
            image = image[:, :, :3]
        arr_rgb = image[..., ::-1]
        arr_rgb = np.ascontiguousarray(arr_rgb)
        height, width = arr_rgb.shape[:2]
        return pygame.image.frombuffer(arr_rgb.data, (width, height), "RGB")

    def _clamp_to_image(self, pos):
        img_w, img_h = self._image_area
        if img_w == 0 or img_h == 0:
            return (0, 0)
        return (max(0, min(pos[0], img_w - 1)),
                max(0, min(pos[1], img_h - 1)))

    def _set_zoom_factor(self, zoom):
        # Snap to the closest allowed zoom \<= computed zoom, falling back to min/max bounds
        candidates = [z for z in self._zoom_factors if z <= zoom]
        if candidates:
            self._zoom_factor = max(candidates)
        else:
            # If all allowed zooms are \> computed zoom, clamp to the smallest allowed
            self._zoom_factor = min(self._zoom_factors)

    def _ensure_zoom_state(self, image_shape):
        if self.input_image is None:
            return
        # --- Compute initial zoom factor on first image ---
        if self._zoom_factor == -1:  # Detect uninitialized zoom factor
            img_h, img_w = image_shape[:2]
            info_panel_w = 0 if self._hide_overlay else self.info_panel_size[0]
            avail_w = self.max_w - info_panel_w
            avail_h = self.max_h
            zoom_x = avail_w / img_w if img_w > avail_w else 1.0
            zoom_y = avail_h / img_h if img_h > avail_h else 1.0
            zoom = min(zoom_x, zoom_y, 1.0)
            self._set_zoom_factor(zoom)
            self._zoom_center = (img_w // 2, img_h // 2)
        if self._zoom_factor != self._previous_zoom_factor:
            if self._zoom_center == (0, 0):
                self._zoom_center = (image_shape[1] // 2, image_shape[0] // 2)
            self._update_zoom_roi_from_center(image_shape)
            if self.roi_coordinates:
                self._selection_positions = self._image_bounds_to_selection(*self.roi_coordinates)
            self._previous_zoom_factor = self._zoom_factor

    def _update_zoom_roi_from_center(self, image_shape):
        img_h, img_w = image_shape[:2]
        zoom = self._zoom_factor
        info_panel_w = 0 if self._hide_overlay else self.info_panel_size[0]
        avail_w = self.max_w - info_panel_w
        avail_h = self.max_h

        # Compute the zoomed region size (in image pixels)
        roi_w = min(img_w, max(1, int(round(img_w / zoom))))
        roi_h = min(img_h, max(1, int(round(img_h / zoom))))
        cx = int(np.clip(self._zoom_center[0], 0, img_w - 1))
        cy = int(np.clip(self._zoom_center[1], 0, img_h - 1))
        x1 = max(0, min(cx - roi_w // 2, img_w - roi_w))
        y1 = max(0, min(cy - roi_h // 2, img_h - roi_h))
        x2 = x1 + roi_w
        y2 = y1 + roi_h

        # Now, if the zoomed region (after scaling) would exceed the available window, crop it
        disp_w = min(int(roi_w * zoom), avail_w)
        disp_h = min(int(roi_h * zoom), avail_h)
        # If the display area is smaller than the zoomed region, crop the ROI accordingly
        if disp_w < int(roi_w * zoom):
            # Crop horizontally
            crop_w = int(disp_w / zoom)
            x1 = max(0, min(cx - crop_w // 2, img_w - crop_w))
            x2 = x1 + crop_w
            roi_w = crop_w
        if disp_h < int(roi_h * zoom):
            # Crop vertically
            crop_h = int(disp_h / zoom)
            y1 = max(0, min(cy - crop_h // 2, img_h - crop_h))
            y2 = y1 + crop_h
            roi_h = crop_h

        self._zoom_start_roi = (x1, y1)
        self._zoom_end_roi = (x2, y2)
        self._zoomed_display_size = (disp_w, disp_h)

    def _build_zoomed_surface(self):
        region = self._extract_zoom_region()
        if region is None:
            return None
        zoom = self._zoom_factor
        # Use the computed display size to ensure window never exceeds screen
        target_size = getattr(self, "_zoomed_display_size", None)
        if target_size is None:
            base_size = (region.shape[1], region.shape[0])
            if zoom != 1.0:
                target_size = (max(1, int(round(base_size[0] * zoom))),
                               max(1, int(round(base_size[1] * zoom))))
            else:
                target_size = base_size
        # --- ADDED: Clamp target_size to available screen area ---
        target_size = (
            min(target_size[0], self.max_w),
            min(target_size[1], self.max_h)
        )
        # Convert to 8-bit
        if target_size != region.shape[1::-1]:
            interpolation = cv2.INTER_NEAREST if self._zoom_factor >= 2 else cv2.INTER_LINEAR
            region = cv2.resize(region, target_size, interpolation=interpolation)
        if region.dtype != np.uint8:
            max_val = float((1 << self._bits_per_pixel) - 1)
            region = cv2.convertScaleAbs(region, alpha=255.0 / max_val, beta=0)
        if region.ndim == 2:
            region = cv2.cvtColor(region, cv2.COLOR_GRAY2BGR)
        return region

    def _display_point_to_image(self, pos):
        if self.input_image is None:
            return (0, 0)
        offset_x, offset_y = self._zoom_start_roi

        # Use the zoomed display size for correct mapping
        disp_w, disp_h = getattr(self, "_zoomed_display_size", (self.input_image.shape[1], self.input_image.shape[0]))
        x = offset_x + int(np.clip(pos[0] / disp_w * (self._zoom_end_roi[0] - self._zoom_start_roi[0]), 0, self.input_image.shape[1] - 1))
        y = offset_y + int(np.clip(pos[1] / disp_h * (self._zoom_end_roi[1] - self._zoom_start_roi[1]), 0, self.input_image.shape[0] - 1))
        return x, y

    def _selection_to_image_bounds(self):
        """
        Convert selection coordinates from overlay [(sx1, sy1), (sx2, sy2)] to roi coordinates from input image.
        Returns: image ROI coordinates as (x0, y0, x1, y1) or None if selection is not valid.
        """
        if self._selection_state != self.SELECTION_IS_VALID:  # or self.input_image is None:
            self._selection_positions = [(0, 0), (0, 0)]
            self._roi_coordinates = (0, 0, 0, 0)
            return None
        (sx1, sy1), (sx2, sy2) = self._selection_positions
        p1 = self._display_point_to_image((min(sx1, sx2), min(sy1, sy2)))
        p2 = self._display_point_to_image((max(sx1, sx2), max(sy1, sy2)))
        ix1, ix2 = sorted((p1[0], p2[0]))
        iy1, iy2 = sorted((p1[1], p2[1]))
        img_h, img_w = self.input_image.shape[:2]
        ix2 = min(max(ix2 + 1, ix1 + 1), img_w)
        iy2 = min(max(iy2 + 1, iy1 + 1), img_h)
        if ix2 <= ix1 or iy2 <= iy1:
            return None
        return ix1, iy1, ix2, iy2

    def _image_bounds_to_selection(self, x0: int, y0: int, x1: int, y1: int):
        """
        Convert image coordinates (x0, y0, x1, y1) to selection coordinates in the overlay image.
        Returns selection positions as [(sx1, sy1), (sx2, sy2)].
        """
        # Map image coordinates to display (selection) coordinates
        def image_point_to_display(ix, iy):
            offset_x, offset_y = self._zoom_start_roi
            disp_w, disp_h = getattr(self, "_zoomed_display_size", (self.input_image.shape[1], self.input_image.shape[0]))
            rx = (ix - offset_x) / max(1, self._zoom_end_roi[0] - self._zoom_start_roi[0])
            ry = (iy - offset_y) / max(1, self._zoom_end_roi[1] - self._zoom_start_roi[1])
            sx = int(rx * disp_w)
            sy = int(ry * disp_h)
            return (max(0, sx), max(0, sy))
        p1 = image_point_to_display(x0, y0)
        p2 = image_point_to_display(x1, y1)
        return p1, p2

    def _extract_zoom_region(self):
        if self.input_image is None:
            return None
        x1, y1 = self._zoom_start_roi
        x2, y2 = self._zoom_end_roi
        return self.input_image[y1:y2, x1:x2]

    def _compute_new_zoom_roi(self, wheel_delta):
        if self.input_image is None or wheel_delta == 0:
            return
        if wheel_delta > 0:
            self._set_zoom_factor(self._zoom_factor * 2)
        elif wheel_delta < 0:
            self._set_zoom_factor(self._zoom_factor / 2)

        self._zoom_center = self._display_point_to_image(self._cursor_position)
        self._ensure_zoom_state(self.input_image.shape)
        self._update_zoom_roi_from_center(self.input_image.shape)

    def _handle_events(self):
        SmartImshow._pump_events()
        if self._window_queue_key is None:
            return
        queue = SmartImshow._event_queues.get(self._window_queue_key)
        if queue is None:
            return
        self._last_key = 0
        img_ready = self._image_area[0] > 0 and self._image_area[1] > 0
        while queue:
            event = queue.popleft()
            if event.type == pygame.QUIT:
                self._last_key = self.ESCAPE_KEY
            elif event.type == pygame.KEYDOWN:
                if self._shift:
                    # SHIFT is hold
                    self._last_key = (pygame.KMOD_SHIFT, self.ESCAPE_KEY if event.key == pygame.K_ESCAPE else event.key)
                elif self._ctrl:
                    # CTRL is hold
                    self._last_key = (pygame.KMOD_CTRL, self.ESCAPE_KEY if event.key == pygame.K_ESCAPE else event.key)
                else:
                    self._ctrl = bool(event.mod & pygame.KMOD_CTRL)
                    self._shift = bool(event.mod & pygame.KMOD_SHIFT)
                    self._last_key = self.ESCAPE_KEY if event.key == pygame.K_ESCAPE else event.key
            elif event.type == pygame.KEYUP:
                # Clear modifiers
                self._shift = self._ctrl = False
            elif img_ready and event.type == pygame.MOUSEMOTION:
                if event.pos[0] < self._image_area[0] and event.pos[1] < self._image_area[1]:
                    self._cursor_position = self._clamp_to_image(event.pos)
            elif img_ready and event.type == pygame.MOUSEBUTTONDOWN:
                if event.pos[0] >= self._image_area[0] or event.pos[1] >= self._image_area[1]:
                    continue
                pos = self._clamp_to_image(event.pos)
                if event.button == 1:
                    self._selection_state = self.SELECTION_ON_GOING
                    self._button_down = pos
                    self._button_up = pos
                elif event.button == 3:
                    self._selection_state = self.NO_SELECTION
            elif img_ready and event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                if event.pos[0] >= self._image_area[0] or event.pos[1] >= self._image_area[1]:
                    continue
                self._button_up = self._clamp_to_image(event.pos)
                self._finalize_selection()
            elif img_ready and event.type == pygame.MOUSEWHEEL:
                mouse_pos = pygame.mouse.get_pos()
                if mouse_pos[0] < self._image_area[0] and mouse_pos[1] < self._image_area[1]:
                    self._cursor_position = self._clamp_to_image(mouse_pos)
                    self._compute_new_zoom_roi(event.y)

    def _finalize_selection(self):
        x1, y1 = self._button_down
        x2, y2 = self._button_up
        if x1 == x2 or y1 == y2:
            self._selection_state = self.NO_SELECTION
            self._selection_positions = [(0, 0), (0, 0)]
            self._roi_coordinates = (0, 0, 0, 0)
            return
        self._selection_positions = [(min(x1, x2), min(y1, y2)),
                                     (max(x1, x2), max(y1, y2))]
        self._selection_state = self.SELECTION_IS_VALID
        self._roi_coordinates = self._selection_to_image_bounds()

    def _draw_selection(self, region):
        if self._selection_state == self.SELECTION_IS_VALID:
            # Selection is in display coordinates, same as `region` size
            x1, y1 = self._selection_positions[0]
            x2, y2 = self._selection_positions[1]
            x1, x2 = sorted((x1, x2))
            y1, y2 = sorted((y1, y2))
            h, w = region.shape[:2]
            x1 = max(0, min(x1, w - 1))
            x2 = max(0, min(x2, w - 1))
            y1 = max(0, min(y1, h - 1))
            y2 = max(0, min(y2, h - 1))
            if x1 == x2 or y1 == y2:
                return
            # Draw yellow rectangle in BGR (because `region` is OpenCV-style BGR)
            cv2.rectangle(region, (x1, y1), (x2, y2), self._roi_color[::-1], 2)

    def _draw_grid(self, region):
        if not self._add_grid:
            return
        height, width = region.shape[:2]
        cell_w = width // 4
        cell_h = height // 4
        for row in range(4):
            for col in range(4):
                x = col * cell_w
                y = row * cell_h
                x2 = x + cell_w
                y2 = y + cell_h
                color = self._grid_colors[row][col]
                # `color` is RGB; convert to BGR for OpenCV
                bgr = (color[2], color[1], color[0])
                cv2.rectangle(region, (x, y), (x2, y2), bgr, 2)
                # Calculate the position of the text and draw it
                text_to_draw = f"{self._grid_values[row][col]}"
                for line_to_draw in text_to_draw.split("\n"):
                    cv2.putText(region, line_to_draw, (x + 10, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, bgr, 1)
                    (text_width, text_height), baseline = cv2.getTextSize(line_to_draw, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    y += text_height + 10

    def _update_info_panel(self):
        if self.input_image is None:
            return
        panel = self.info_surface
        panel.fill(self._background_color)
        lines = []
        cursor_display = self._cursor_position
        cursor_image = self._display_point_to_image(cursor_display)
        pixel_value = self.input_image[cursor_image[1], cursor_image[0]]
        if pixel_value.size == 3:
            pixel_value = f"({pixel_value[2]}, {pixel_value[1]}, {pixel_value[0]})"  # BGR to RGB
        lines.append(f"Cursor: {cursor_image}")
        lines.append(f"Pixel: {pixel_value}")
        lines.append(f"Zoom: {self._zoom_factor:.2f}x")
        image_mean, image_std = cv2.meanStdDev(self.input_image)
        image_mean = np.round(float(image_mean.mean()), 2)
        image_std = np.round(float(image_std.mean()), 2)
        lines.append(f"Mean: {image_mean:.2f}")
        lines.append(f"Std: {image_std:.2f}")
        if self._overlay_text is not None:
            if not isinstance(self._overlay_text, (tuple, list)):
                self._overlay_text = [self._overlay_text]
            for line in self._overlay_text:
                lines.append(str(line))
        bounds = self._selection_to_image_bounds()
        if bounds is not None:
            ix1, iy1, ix2, iy2 = bounds
            selection = self.input_image[iy1:iy2, ix1:ix2]
            if selection.size:
                lines.append(f"Sel mean: {np.mean(selection):.2f}")
                lines.append(f"Sel std: {np.std(selection):.2f}")
        y = 10
        for text in lines:
            panel.blit(self.font.render(text, True, self._text_color), (10, y))
            y += 32

    def _render(self):
        if self.input_image is None:
            return
        # self._ensure_zoom_state(self.input_image.shape)
        region = self._build_zoomed_surface()
        if region is None:
            return
        self._image_area = region.shape[1::-1]
        self._ensure_window(self._image_area)
        if self._canvas_surface is None or self.renderer is None:
            return
        if not self._hide_overlay:
            self._draw_selection(region)
            self._draw_grid(region)
        canvas = self._canvas_surface
        canvas.fill(self._background_color)
        surface = self._numpy_to_surface(region)
        canvas.blit(surface, (0, 0))
        if not self._hide_overlay:
            self._update_info_panel()
            canvas.blit(self.info_surface, (surface.get_width(), 0))
        texture = Texture.from_surface(self.renderer, canvas)
        try:
            self.renderer.clear()
            texture.draw()
            self.renderer.present()
        finally:
            getattr(texture, "destroy", lambda: None)()

    def close(self):
        if self._window_queue_key is not None:
            SmartImshow._event_queues.pop(self._window_queue_key, None)
            self._window_queue_key = None
        if self.renderer is not None:
            getattr(self.renderer, "destroy", lambda: None)()
            self.renderer = None
        if self.window is not None:
            getattr(self.window, "destroy", lambda: None)()
            self.window = None

    def hide(self):
        """Hide the SmartImshow window without destroying the Python object.
        """
        if self._hidden_by_user:
            return
        # Close underlying resources but keep all internal state
        self.close()
        self._hidden_by_user = True

    def show(self):
        """Show (or recreate) the SmartImshow window if it was hidden.
        If no image has been set yet, this will create an empty window sized to
        the last known image area (or a minimal window). If an image is present
        it will render it immediately.
        """
        if not self._hidden_by_user:
            return
        self._hidden_by_user = False
        # Ensure window is created and render current image if any
        # Determine a sensible display size
        display_size = self._image_area if self._image_area != (0, 0) else (
            (self.input_image.shape[1], self.input_image.shape[0]) if self.input_image is not None else (200, 200)
        )
        # Create the window
        try:
            self._ensure_window(display_size)
        except Exception:
            # If window creation fails, leave hidden flag as False but avoid raising
            return
        # If we have content, update zoom/state and render once
        if self.input_image is not None:
            try:
                self._ensure_zoom_state(self.input_image.shape)
                self._handle_events()
                self._render()
            except Exception:
                # Don't let rendering issues break show()
                pass

    @property
    def visible(self) -> bool:
        """Return True if the SmartImshow window is currently visible (not hidden nor destroyed)."""
        return not self._hidden_by_user and self.window is not None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def set_image(self, image, bits_per_pixel=8, add_grid=False,
                  grid_values=None, grid_colors=None, hide_overlay=None, overlay_text=None):
        self.input_image = image
        self._bits_per_pixel = bits_per_pixel
        self._add_grid = add_grid
        if hide_overlay is not None:
            self._hide_overlay = hide_overlay
        if grid_values is not None:
            self._grid_values = grid_values
        if grid_colors is not None:
            self._grid_colors = grid_colors
        self._overlay_text = overlay_text

        if self._hidden_by_user:
            # If the window has been hidden by the user, only update the stored image and metadata.
            return self._last_key

        self._ensure_zoom_state(image.shape)
        self._handle_events()
        self._render()
        return self._last_key

    def save_image(self, saving_path, overlay=False):
        """Save the current frame. When overlay is True, dump the full canvas (image + info panel)."""
        if self.input_image is None:
            raise ValueError("No image available to save.")
        if overlay:
            if self._canvas_surface is None:
                self._render()
            surface = self._canvas_surface or self._numpy_to_surface(self.input_image)
        else:
            surface = self._numpy_to_surface(self.input_image)
        pygame.image.save(surface, saving_path)


class ViewerManager:
    def __init__(self):
        # Keep a registry of created viewers for management
        self.viewers = {}
        self.sensors = {}
        self.ui_handlers = {}

    def create_viewer(self, window_id:str, window_name:str="SmartImshow", sensor_dll=None, ui_handler=None) -> None:
        """
        Creates a viewer object inside the manager. The viewer is stored in the manager's attributes with the key
        `window_id` and can be accessed directly by using `viewer_manager.window_id`.
        Args:
            window_id: must be a valid Python identifier (no spaces or special chars, and must not start with a digit)
            window_name: the text to display in the title bar of the viewer window
            sensor_dll (optional): the sensor DLL object associated to this viewer for interaction with device
            ui_handler (optional): the function that will handle the key presses in the UI and interact with the sensor

        Returns:
            None
        """
        # Validate window_id: . This prevents setattr from raising or creating
        # invalid attributes. Accept only [A-Za-z_][A-Za-z0-9_]*
        if not isinstance(window_id, str) or not window_id:
            raise ValueError("window_id must be a non-empty string")
        if not re.match(r'^[A-Za-z_][A-Za-z0-9_]*$', window_id):
            raise ValueError("window_id must be a valid identifier: only letters, digits and underscore allowed, and must not start with a digit")

        if getattr(self, window_id, None) is None:
            try:
                viewer = SmartImshow(window_name=window_name)
            except Exception as e:
                raise RuntimeError(f"Failed to create SmartImshow: {e}")
            setattr(self, window_id, viewer)
            self.viewers[window_id] = getattr(self, window_id)
            self.sensors[window_id] = sensor_dll
            if ui_handler is not None:
                self.ui_handlers[window_id] = ui_handler

    def close_all(self):
        for viewer in self.viewers.values():
            viewer.close()
        self.viewers.clear()

    def _dummy_ui_handler(self, *args, **kwargs) -> int:
        """Dummy ui_handler that does nothing."""
        return 0

    def set_image_get_ui(self, window_id: str, image, metadata, add_grid=False,
                  grid_values=None, grid_colors=None, hide_overlay=None, overlay_text=None):
        """

        Args:
            window_id (str): target window ID
            image (ndarray): image to be shown
            metadata (dict): the metadata dictionary associated to the image
            add_grid (bool): show overlay grid
            grid_values (list): values to be shown in the grid
            grid_colors (tuple): color of the grid overlay:
            hide_overlay (bool): show or hide the side overlay panel with pixel info
            overlay_text (list of str): lines of text to be shown in the overlay panel

        Returns: key press or UI handler managed code (int or tuple)

        """
        k = self.viewers[window_id].set_image(  # Update image in viewer window and get key press
            image, metadata['bits_per_pixel'], add_grid,
            grid_values, grid_colors, hide_overlay, overlay_text
        )
        ui_handled_k = self.ui_handlers.get(window_id, self._dummy_ui_handler)(  # Call the UI key press handler and get its return
            self.sensors[window_id],
            self.viewers[window_id],
            metadata,
            k
        )
        if ui_handled_k == 0:
            # If UI handler didn't return specific value, simply return the pressed key
            return k
        # UI handler returned specific code, return this one
        return ui_handled_k

    def show(self, window_id: str):
        self.viewers[window_id].show()

    def hide(self, window_id: str):
        self.viewers[window_id].hide()

    def is_visible(self, window_id: str):
        return self.viewers[window_id].visible


class FpsCounterHelper(object):
    def __init__(self):
        """
        Small helper to:
          - Compute frame rate for both sensor's streaming using sensor's frame counter and captured frame's
            timestamp (should be obtained by time.perf_counter() at the moment of frame capture in order to be accurate).
          - Check the number of missed frames based on the sensor's frame counter, the helper's function
            get_missed_frames_count() should be called at each loop of the running script.
        Examples:
            fps_counter = FpsCounterHelper()
            fps_stream, fps_view = fps_counter.get_fps(metadata['frame_counter'], metadata['timestamp'])
            missed_frames = fps_counter.get_missed_frames_count(metadata['frame_counter'])
        """
        self._last_timestamp = time.perf_counter()
        self._last_frame_counter = 0
        self._last_frame_counter_missing = 0
        self._last_call_timestamp = time.time()
        self._fps_stream = deque(maxlen=10)
        self._fps_loop = deque(maxlen=10)
        self._missed_frames_count = 0

    def get_fps(self, frame_counter: int, frame_perf_timestamp: float) -> tuple[float, float]:
        """
        Compute the average frame rate for both sensor's streaming and viewer loop using time between 2 calls of the
        function by using the frame counter from sensor's status and captured frame's timestamp.
        Args:
            frame_counter:          the sensor's frame counter from status lines of the grabbed image.
            frame_perf_timestamp:   the timestamp obtained by time.perf_counter() at the moment of frame capture (to be
                                    accurate) for streaming FPS estimation.

        Returns:
            A tuple containing the estimated streaming FPS and viewer loop FPS (fps_stream, fps_view), both rounded
            to 1 decimal place. If the duration between calls is zero (which can happen on the first call),
            returns (nan, nan).
        """
        call_timestamp = time.time()
        duration_view = (call_timestamp - self._last_call_timestamp)
        duration_stream = (frame_perf_timestamp - self._last_timestamp)
        if duration_view and duration_stream:
            self._fps_stream.append((frame_counter - self._last_frame_counter) / duration_stream)
            self._fps_loop.append(1 / duration_view)
            self._last_timestamp = frame_perf_timestamp
            self._last_frame_counter = frame_counter
            self._last_call_timestamp = call_timestamp
            return float(np.round(np.mean(self._fps_stream), 1)), float(np.round(np.mean(self._fps_loop), 1))
        return np.nan, np.nan

    def get_missed_frames_count(self, frame_counter: int) -> int:
        """
        Computes and returns the cumulated number of missed frames between each call based on the sensor's frame counter.
        Args:
            frame_counter: the sensor's frame counter from status lines of the grabbed image

        Returns:
            The cumulated number of missed frames
        """
        self._missed_frames_count += frame_counter - self._last_frame_counter_missing - 1
        self._last_frame_counter_missing = frame_counter
        return max(0, self._missed_frames_count)
