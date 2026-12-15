from __future__ import annotations

import base64
import json
import math
import re
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Union

import numpy as np
import piexif
from PIL import Image


SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".raw", ".pgm", ".ppm", ".pbm", ".tif", ".tiff"}
SUPPORTED_RAW_BIT_DEPTHS = {8, 10, 12, 14, 16, 18}


@dataclass
class SaveResult:
    image_path: Path
    full_json_path: Optional[Path]
    summary_json_path: Optional[Path]


class ImageMetadataWriter:
    """
    Production-oriented image metadata writer for sensor pipelines.

    Features
    --------
    - Save image with EXIF (JPEG/TIFF)
    - Save image as PNG, RAW, PGM, PPM, or PBM
    - Save full JSON sidecar
    - Save summary JSON sidecar
    - Handle numpy arrays, numpy scalars, bytes, nested structures
    - Optional auto-generated filenames from metadata
    - Optional read-back helpers

    Recommended usage
    -----------------
        writer = ImageMetadataWriter(
            make="STMicroelectronics",
            model="Custom ST Sensor",
            software="Capture Pipeline"
        )

        result = writer.save(
            image=img,
            output_path="capture.pgm",
            metadata=metadata,
            write_full_json=True,
            write_summary_json=True
        )
    """

    DEFAULT_SUMMARY_KEYS = [
        "frame_counter",
        "timestamp",
        "color_mode",
        "shutter_mode",
        "expo",
        "expo_mode",
        "hdr",
        "width",
        "height",
        "bits_per_pixel",
        "analog_gain",
        "digital_gain_r",
        "digital_gain_g",
        "digital_gain_b",
        "digital_gain_ir",
        "integration_time_primary",
        "integration_time_short",
        "integration_time_ir",
        "temperature_1",
        "temperature_2",
        "device_model_id",
        "device_revision",
        "device_variant",
        "fwpatch_revision",
        "rom_revision",
        "ui_revision",
        "orientation",
        "frame_length",
        "line_length",
        "roi_selection",
        "current_context",
        "system_error",
        "system_warning",
        "system_fsm_state",
    ]

    DEFAULT_EXCLUDE_FROM_SUMMARY = [
        "histogram_0",
        "histogram_1",
        "histogram_2",
        "stat_zones",
        "reserved_1bis",
        "reserved_2",
        "reserved_3",
    ]

    DEFAULT_EXCLUDE_FROM_EXIF_COMMENT = [
        "histogram_0",
        "histogram_1",
        "histogram_2",
        "stat_zones",
        "device_number",
        "reserved_1bis",
        "reserved_2",
        "reserved_3",
    ]

    def __init__(
        self,
        make: str = "STMicroelectronics",
        model: str = "Unknown Sensor",
        software: str = "ImageMetadataWriter",
        json_indent: int = 2,
        exif_user_comment_max_len: int = 2000,
    ) -> None:
        self.make = make
        self.model = model
        self.software = software
        self.json_indent = json_indent
        self.exif_user_comment_max_len = exif_user_comment_max_len

    # =========================================================================
    # Public API
    # =========================================================================
    def save(
            self,
            image,
            output_path,
            metadata,
            write_full_json=True,
            write_summary_json=True,
            full_json_path=None,
            summary_json_path=None,
            jpeg_quality=95,
            array_channel_order: str = "RGB",
            overwrite=True,
            auto_filename=False,
            output_dir=None,
            image_extension=".jpg",
            exclude_from_full_json=None,
            exclude_from_summary_json=None,
            bit_depth: Optional[int] = None,
            preserve_bit_depth: bool = False,
            shift_bits_to_msb: bool = False,
    ) -> SaveResult:
        """
        Save image, EXIF metadata, and optional JSON sidecars.

        Parameters
        ----------
        image:
            PIL image, NumPy array, or image file path.
        output_path:
            Output image path. Can be None if auto_filename=True.
        metadata:
            Full metadata dictionary.
        write_full_json:
            Write full metadata sidecar as JSON.
        write_summary_json:
            Write compact summary sidecar as JSON.
        full_json_path:
            Explicit path for full JSON sidecar.
        summary_json_path:
            Explicit path for summary JSON sidecar.
        jpeg_quality:
            JPEG quality if output format is JPEG.
        array_channel_order:
            Channel order for NumPy arrays, e.g., "RGB" or "BGR".
        overwrite:
            Allow overwriting output files.
        auto_filename:
            Auto-generate image filename from metadata.
        output_dir:
            Directory used with auto_filename=True.
        image_extension:
            Used with auto_filename=True, for example ".jpg" or ".pgm".
        exclude_from_full_json:
            Optional list of top-level keys to exclude from full JSON.
        exclude_from_summary_json:
            Optional list of top-level keys to exclude from summary JSON.
        bit_depth:
            Sensor image bit depth for RAW/PGM/PPM/PBM and optional high-bit-depth PNG/TIFF.
            If omitted, metadata["bits_per_pixel"] is used.
        preserve_bit_depth:
            Save PNG/TIFF grayscale NumPy arrays with their original sensor bit depth instead of normalizing to 8-bit.
            This also disables PNG/TIFF compression. JPEG does not support this mode.
        shift_bits_to_msb:
            For preserved 8-to-16-bit images, left-shift samples into the most significant bits of the 16-bit container.

        Returns
        -------
        SaveResult
        """
        metadata_copy = deepcopy(metadata)

        if auto_filename:
            if output_dir is None:
                output_dir = "."
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            filename = self.build_filename(metadata_copy, extension=image_extension)
            image_path = output_dir / filename
        else:
            if output_path is None:
                raise ValueError("output_path must be provided when auto_filename=False")
            image_path = Path(output_path)
            image_path.parent.mkdir(parents=True, exist_ok=True)

        if image_path.exists() and not overwrite:
            raise FileExistsError(f"Image file already exists: {image_path}")

        self._save_image(
            image=image,
            output_path=image_path,
            metadata=metadata_copy,
            jpeg_quality=jpeg_quality,
            array_channel_order=array_channel_order,
            bit_depth=bit_depth,
            preserve_bit_depth=preserve_bit_depth,
            shift_bits_to_msb=shift_bits_to_msb,
        )

        full_json_written = None
        summary_json_written = None

        if write_full_json:
            if full_json_path is None:
                full_json_path = image_path.with_suffix(".json")
            full_json_path = Path(full_json_path)

            if full_json_path.exists() and not overwrite:
                raise FileExistsError(f"Full JSON file already exists: {full_json_path}")

            full_json_metadata = self.build_full_json_metadata(
                metadata_copy,
                exclude_keys=exclude_from_full_json,
            )
            self._save_json(full_json_metadata, full_json_path)
            full_json_written = full_json_path

        if write_summary_json:
            if summary_json_path is None:
                summary_json_path = image_path.with_name(f"{image_path.stem}.summary.json")
            summary_json_path = Path(summary_json_path)

            if summary_json_path.exists() and not overwrite:
                raise FileExistsError(f"Summary JSON file already exists: {summary_json_path}")

            summary_json_metadata = self.build_summary_metadata(
                metadata_copy,
                exclude_keys=exclude_from_summary_json,
            )
            self._save_json(summary_json_metadata, summary_json_path)
            summary_json_written = summary_json_path

        return SaveResult(
            image_path=image_path,
            full_json_path=full_json_written,
            summary_json_path=summary_json_written,
        )

    def build_filename(
        self,
        metadata: Dict[str, Any],
        extension: str = ".jpg",
        prefix: str = "frame",
    ) -> str:
        """
        Build a filename from metadata.

        Example
        -------
        frame_000342_ts_334829731_dev_1396257840.jpg
        """
        frame_counter = self._safe_int(metadata.get("frame_counter"))
        timestamp = metadata.get("timestamp")
        device_model_id = metadata.get("device_model_id")

        parts = [prefix]

        if frame_counter is not None:
            parts.append(f"{frame_counter:06d}")

        if timestamp is not None:
            ts_norm = self._normalize_timestamp_for_filename(timestamp)
            parts.append(f"ts_{ts_norm}")

        if device_model_id is not None:
            parts.append(f"dev_{self._sanitize_filename_component(str(device_model_id))}")

        return "_".join(parts) + extension

    def build_full_json_metadata(
        self,
        metadata: Dict[str, Any],
        exclude_keys: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """
        Build the full JSON-compatible metadata payload.
        """
        metadata_copy = deepcopy(metadata)

        if exclude_keys:
            for key in exclude_keys:
                metadata_copy.pop(key, None)

        return {
            "writer_info": self._writer_info(),
            "metadata": self._to_json_compatible(metadata_copy),
        }

    def build_summary_metadata(
        self,
        metadata: Dict[str, Any],
        exclude_keys: Optional[Iterable[str]] = None,
        summary_keys: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """
        Build a compact summary metadata payload.
        """
        exclude = set(self.DEFAULT_EXCLUDE_FROM_SUMMARY)
        if exclude_keys:
            exclude.update(exclude_keys)

        if summary_keys is None:
            summary_keys = self.DEFAULT_SUMMARY_KEYS

        summary = {}
        for key in summary_keys:
            if key in metadata and key not in exclude:
                summary[key] = self._to_json_compatible(metadata[key])

        return {
            "writer_info": self._writer_info(),
            "summary": summary,
        }

    def read_json(self, path: Union[str, Path]) -> Dict[str, Any]:
        """
        Read a JSON sidecar file.
        """
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def read_exif(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Read EXIF from an image and return a simplified dictionary.
        """
        image_path = Path(image_path)
        exif_raw = piexif.load(str(image_path))

        decoded = {}
        for ifd_name, ifd_data in exif_raw.items():
            if ifd_name == "thumbnail":
                continue
            if isinstance(ifd_data, dict):
                decoded[ifd_name] = {}
                for tag_id, value in ifd_data.items():
                    tag_name = piexif.TAGS[ifd_name][tag_id]["name"]
                    decoded[ifd_name][tag_name] = self._decode_exif_value(tag_name, value)

        return decoded

    # =========================================================================
    # EXIF construction
    # =========================================================================
    def _build_exif_bytes(self, metadata: Dict[str, Any]) -> bytes:
        now_str = datetime.now().strftime("%Y:%m:%d %H:%M:%S")

        make = self._safe_str(metadata.get("sensor_vendor", self.make))
        model = self._safe_str(metadata.get("sensor_model", self.model))
        software = self._safe_str(metadata.get("software", self.software))

        width = self._safe_int(metadata.get("width"))
        height = self._safe_int(metadata.get("height"))
        orientation = self._map_orientation(metadata.get("orientation"))

        exposure_time = self._extract_exposure_time_rational(metadata)
        iso_value = self._extract_iso(metadata)

        image_description = self._build_image_description(metadata)
        user_comment = self._build_user_comment(metadata)

        exif_dict = {
            "0th": {},
            "Exif": {},
            "GPS": {},
            "1st": {},
            "thumbnail": None,
        }

        # 0th IFD
        exif_dict["0th"][piexif.ImageIFD.Make] = make.encode("utf-8")
        exif_dict["0th"][piexif.ImageIFD.Model] = model.encode("utf-8")
        exif_dict["0th"][piexif.ImageIFD.Software] = software.encode("utf-8")
        exif_dict["0th"][piexif.ImageIFD.ImageDescription] = image_description.encode("utf-8")
        exif_dict["0th"][piexif.ImageIFD.DateTime] = now_str.encode("ascii")

        if width is not None:
            exif_dict["0th"][piexif.ImageIFD.ImageWidth] = width
        if height is not None:
            exif_dict["0th"][piexif.ImageIFD.ImageLength] = height
        if orientation is not None:
            exif_dict["0th"][piexif.ImageIFD.Orientation] = orientation

        # Exif IFD
        exif_dict["Exif"][piexif.ExifIFD.DateTimeOriginal] = now_str.encode("ascii")
        exif_dict["Exif"][piexif.ExifIFD.DateTimeDigitized] = now_str.encode("ascii")
        exif_dict["Exif"][piexif.ExifIFD.UserComment] = self._encode_user_comment(user_comment)

        if exposure_time is not None:
            exif_dict["Exif"][piexif.ExifIFD.ExposureTime] = exposure_time

        if iso_value is not None:
            exif_dict["Exif"][piexif.ExifIFD.ISOSpeedRatings] = iso_value

        return piexif.dump(exif_dict)

    def _build_image_description(self, metadata: Dict[str, Any]) -> str:
        parts = []

        for key in ("color_mode", "shutter_mode", "expo_mode", "frame_counter"):
            if key in metadata:
                parts.append(f"{key}={metadata[key]}")

        description = "ST sensor capture"
        if parts:
            description += " | " + "; ".join(parts)

        return description

    def _build_user_comment(self, metadata: Dict[str, Any]) -> str:
        compact = {}

        excluded = set(self.DEFAULT_EXCLUDE_FROM_EXIF_COMMENT)
        for key in self.DEFAULT_SUMMARY_KEYS:
            if key in metadata and key not in excluded:
                compact[key] = self._to_json_compatible(metadata[key])

        comment = json.dumps(compact, ensure_ascii=True, separators=(",", ":"))

        if len(comment) > self.exif_user_comment_max_len:
            comment = comment[: self.exif_user_comment_max_len - 3] + "..."

        return comment

    def _encode_user_comment(self, text: str) -> bytes:
        return b"ASCII\x00\x00\x00" + text.encode("ascii", errors="replace")

    def _extract_exposure_time_rational(self, metadata: Dict[str, Any]) -> Optional[tuple[int, int]]:
        """
        EXIF ExposureTime expects seconds as a rational tuple.

        Preferred metadata keys:
        - exposure_time_us
        - exposure_time_ms

        If unavailable, no EXIF ExposureTime is written to avoid incorrect mapping.
        """
        if "exposure_time_us" in metadata:
            us = self._safe_float(metadata.get("exposure_time_us"))
            if us is not None and us > 0:
                return (int(round(us)), 1_000_000)

        if "exposure_time_ms" in metadata:
            ms = self._safe_float(metadata.get("exposure_time_ms"))
            if ms is not None and ms > 0:
                return (int(round(ms)), 1_000)

        return None

    def _extract_iso(self, metadata: Dict[str, Any]) -> Optional[int]:
        """
        Only writes ISO if explicitly provided.

        Sensor internal gains do not necessarily map cleanly to EXIF ISO.
        """
        iso = self._safe_int(metadata.get("iso"))
        if iso is not None and iso > 0:
            return iso
        return None

    def _map_orientation(self, value: Any) -> Optional[int]:
        """
        EXIF orientation values:
        - 1: normal
        - 3: rotated 180
        - 6: rotated 90 CW
        - 8: rotated 270 CW
        """
        val = self._safe_int(value)
        if val in {1, 3, 6, 8}:
            return val
        return None

    # =========================================================================
    # Image IO
    # =========================================================================
    def _save_image(
        self,
        image,
        output_path: Path,
        metadata: Dict[str, Any],
        jpeg_quality: int,
        array_channel_order: str,
        bit_depth: Optional[int],
        preserve_bit_depth: bool,
        shift_bits_to_msb: bool,
    ) -> None:
        suffix = output_path.suffix.lower()
        if suffix not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {suffix}")

        if suffix == ".raw":
            self._save_raw_image(image, output_path, self._resolve_bit_depth(bit_depth, metadata))
            return

        if suffix == ".pgm":
            self._save_pgm_image(image, output_path, self._resolve_bit_depth(bit_depth, metadata))
            return

        if suffix == ".ppm":
            self._save_ppm_image(image, output_path, self._resolve_bit_depth(bit_depth, metadata), array_channel_order)
            return

        if suffix == ".pbm":
            self._save_pbm_image(image, output_path, self._resolve_bit_depth(bit_depth, metadata))
            return

        img = self._load_image(
            image,
            array_channel_order=array_channel_order,
            output_path=output_path,
            metadata=metadata,
            bit_depth=bit_depth,
            preserve_bit_depth=preserve_bit_depth,
            shift_bits_to_msb=shift_bits_to_msb,
        )
        exif_bytes = self._build_exif_bytes(metadata) if self._supports_exif(output_path) else None
        self._save_image_with_exif(
            img=img,
            output_path=output_path,
            exif_bytes=exif_bytes,
            jpeg_quality=jpeg_quality,
            preserve_bit_depth=preserve_bit_depth,
        )

    def _load_image(
        self,
        image,
        array_channel_order: str = "RGB",
        output_path: Optional[Path] = None,
        metadata: Optional[Dict[str, Any]] = None,
        bit_depth: Optional[int] = None,
        preserve_bit_depth: bool = False,
        shift_bits_to_msb: bool = False,
    ) -> Image.Image:
        if isinstance(image, Image.Image):
            return image

        if isinstance(image, np.ndarray):
            suffix = output_path.suffix.lower() if output_path is not None else ""
            if preserve_bit_depth and suffix in {".png", ".tif", ".tiff"}:
                return self._numpy_to_high_bit_depth_pil(
                    image,
                    bit_depth=self._resolve_bit_depth(bit_depth, metadata or {}),
                    shift_bits_to_msb=shift_bits_to_msb,
                )
            return self._numpy_to_pil(image, channel_order=array_channel_order)

        return Image.open(image)

    def _numpy_to_pil(self, array: np.ndarray, channel_order: str = "RGB") -> Image.Image:
        """
        Convert a NumPy array to a PIL image.

        Supported channel orders:
        - "L" or "GRAY" for grayscale
        - "RGB"
        - "BGR"
        - "RGBA"
        - "BGRA"
        """
        if not isinstance(array, np.ndarray):
            raise TypeError("Expected a numpy.ndarray")

        channel_order = channel_order.upper()

        if array.ndim == 2:
            if array.dtype != np.uint8:
                array = self._normalize_to_uint8(array)
            return Image.fromarray(array, mode="L")

        if array.ndim != 3:
            raise ValueError(f"Unsupported numpy image shape: {array.shape}")

        if array.dtype != np.uint8:
            array = self._normalize_to_uint8(array)

        channels = array.shape[2]

        if channels == 1:
            return Image.fromarray(array[:, :, 0], mode="L")

        if channels == 3:
            if channel_order == "RGB":
                return Image.fromarray(array, mode="RGB")
            elif channel_order == "BGR":
                return Image.fromarray(array[:, :, ::-1], mode="RGB")
            else:
                raise ValueError(
                    f"Unsupported channel_order '{channel_order}' for 3-channel image. "
                    "Use 'RGB' or 'BGR'."
                )

        if channels == 4:
            if channel_order == "RGBA":
                return Image.fromarray(array, mode="RGBA")
            elif channel_order == "BGRA":
                return Image.fromarray(array[:, :, [2, 1, 0, 3]], mode="RGBA")
            else:
                raise ValueError(
                    f"Unsupported channel_order '{channel_order}' for 4-channel image. "
                    "Use 'RGBA' or 'BGRA'."
                )

        raise ValueError(f"Unsupported numpy image shape: {array.shape}")

    def _normalize_to_uint8(self, array: np.ndarray) -> np.ndarray:
        arr = np.asarray(array, dtype=np.float32)
        min_val = float(np.min(arr))
        max_val = float(np.max(arr))

        if math.isclose(max_val, min_val):
            return np.zeros(arr.shape, dtype=np.uint8)

        norm = (arr - min_val) / (max_val - min_val)
        return np.clip(norm * 255.0, 0, 255).astype(np.uint8)

    def _save_image_with_exif(
        self,
        img: Image.Image,
        output_path: Path,
        exif_bytes: Optional[bytes],
        jpeg_quality: int,
        preserve_bit_depth: bool,
    ) -> None:
        suffix = output_path.suffix.lower()

        if suffix in {".jpg", ".jpeg"}:
            if preserve_bit_depth:
                raise ValueError("JPEG cannot preserve high bit depth or be saved uncompressed. Use PNG or TIFF.")
            if img.mode not in {"L", "RGB"}:
                img = img.convert("RGB")
            if exif_bytes is not None:
                img.save(output_path, format="JPEG", quality=jpeg_quality, exif=exif_bytes)
            else:
                img.save(output_path, format="JPEG", quality=jpeg_quality)

        elif suffix in {".tif", ".tiff"}:
            save_options = {"compression": "raw"} if preserve_bit_depth else {}
            if exif_bytes is not None:
                img.save(output_path, format="TIFF", exif=exif_bytes, **save_options)
            else:
                img.save(output_path, format="TIFF", **save_options)

        elif suffix == ".png":
            save_options = {"compress_level": 0} if preserve_bit_depth else {}
            img.save(output_path, format="PNG", **save_options)

    def _numpy_to_high_bit_depth_pil(
        self,
        array: np.ndarray,
        bit_depth: int,
        shift_bits_to_msb: bool,
    ) -> Image.Image:
        if array.ndim == 3 and array.shape[2] == 1:
            array = array[:, :, 0]
        if array.ndim != 2:
            raise ValueError(f"High-bit-depth PNG/TIFF expects a grayscale image, got shape: {array.shape}")
        if bit_depth > 16:
            raise ValueError("PNG/TIFF high-bit-depth saving supports up to 16 bits per sample")

        unsigned = self._numpy_image_to_unsigned(array, bit_depth).astype(np.uint16, copy=False)
        if shift_bits_to_msb and 8 <= bit_depth < 16:
            unsigned = unsigned << (16 - bit_depth)

        return Image.fromarray(unsigned, mode="I;16")

    def _save_raw_image(self, image, output_path: Path, bit_depth: int) -> None:
        self._numpy_image_to_unsigned(image, bit_depth).tofile(output_path)

    def _save_pgm_image(self, image, output_path: Path, bit_depth: int) -> None:
        array = self._numpy_image_to_unsigned(image, bit_depth)
        if array.ndim == 3 and array.shape[2] == 1:
            array = array[:, :, 0]
        if array.ndim != 2:
            raise ValueError(f"PGM expects a grayscale image, got shape: {array.shape}")

        height, width = array.shape
        self._save_portable_anymap(output_path, "P5", "P2", width, height, bit_depth, array)

    def _save_ppm_image(self, image, output_path: Path, bit_depth: int, array_channel_order: str) -> None:
        array = self._numpy_image_to_unsigned(image, bit_depth)
        if array.ndim == 2:
            array = np.repeat(array[:, :, np.newaxis], 3, axis=2)
        elif array.ndim == 3 and array.shape[2] == 1:
            array = np.repeat(array, 3, axis=2)
        elif array.ndim == 3 and array.shape[2] in {3, 4}:
            channel_order = array_channel_order.upper()
            if channel_order == "BGR":
                array = array[:, :, [2, 1, 0]]
            elif channel_order == "RGB":
                array = array[:, :, :3]
            else:
                raise ValueError("PPM supports array_channel_order 'RGB' or 'BGR'")
        else:
            raise ValueError(f"PPM expects a grayscale or RGB/BGR image, got shape: {array.shape}")

        height, width, _ = array.shape
        self._save_portable_anymap(output_path, "P6", "P3", width, height, bit_depth, array)

    def _save_pbm_image(self, image, output_path: Path, bit_depth: int) -> None:
        if bit_depth > 8:
            raise ValueError("PBM supports only 8-bit input. Use PGM, PPM, PNG, TIFF, or RAW for higher bit depths.")

        array = self._numpy_image_to_unsigned(image, bit_depth)
        if array.ndim == 3 and array.shape[2] == 1:
            array = array[:, :, 0]
        if array.ndim != 2:
            raise ValueError(f"PBM expects a grayscale image, got shape: {array.shape}")

        height, width = array.shape
        threshold = (1 << bit_depth) // 2
        black_pixels = array < threshold

        with output_path.open("wb") as f:
            f.write(f"P4\n{width} {height}\n".encode("ascii"))
            f.write(np.packbits(black_pixels, axis=1, bitorder="big").tobytes())

    def _save_portable_anymap(
        self,
        output_path: Path,
        binary_magic: str,
        ascii_magic: str,
        width: int,
        height: int,
        bit_depth: int,
        array: np.ndarray,
    ) -> None:
        max_value = (1 << bit_depth) - 1

        if bit_depth <= 16:
            with output_path.open("wb") as f:
                f.write(f"{binary_magic}\n{width} {height}\n{max_value}\n".encode("ascii"))
                f.write(self._portable_anymap_binary_data(array, bit_depth))
            return

        with output_path.open("w", encoding="ascii", newline="\n") as f:
            f.write(f"{ascii_magic}\n{width} {height}\n{max_value}\n")
            np.savetxt(f, array.reshape(height, -1), fmt="%d")

    def _portable_anymap_binary_data(self, array: np.ndarray, bit_depth: int) -> bytes:
        if bit_depth <= 8:
            return array.astype(np.uint8, copy=False).tobytes()
        return array.astype(">u2", copy=False).tobytes()

    def _numpy_image_to_unsigned(self, image, bit_depth: int) -> np.ndarray:
        if not isinstance(image, np.ndarray):
            image = np.asarray(self._load_image(image))

        if image.size == 0:
            raise ValueError("Cannot save an empty image")

        max_value = (1 << bit_depth) - 1
        dtype = np.uint8 if bit_depth <= 8 else np.uint32 if bit_depth > 16 else np.uint16
        return np.clip(image, 0, max_value).astype(dtype)

    def _resolve_bit_depth(self, bit_depth: Optional[int], metadata: Dict[str, Any]) -> int:
        resolved = self._safe_int(bit_depth if bit_depth is not None else metadata.get("bits_per_pixel"))
        if resolved not in SUPPORTED_RAW_BIT_DEPTHS:
            raise ValueError(f"Unsupported bit depth: {resolved}. Supported values: {sorted(SUPPORTED_RAW_BIT_DEPTHS)}")
        return resolved

    def _supports_exif(self, output_path: Path) -> bool:
        return output_path.suffix.lower() in {".jpg", ".jpeg", ".tif", ".tiff"}

    def _save_json(self, data, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)

        converted = self._to_json_compatible(data)

        with path.open("w", encoding="utf-8") as f:
            json.dump(
                converted,
                f,
                indent=self.json_indent,
                ensure_ascii=False,
                allow_nan=False,
            )

    # =========================================================================
    # JSON conversion
    # =========================================================================
    def _to_json_compatible(self, obj: Any) -> Any:
        if obj is None:
            return None

        if isinstance(obj, np.generic):
            return obj.item()

        if isinstance(obj, np.ndarray):
            return obj.tolist()

        if isinstance(obj, (bytes, bytearray, memoryview)):
            raw = bytes(obj)
            return {
                "__type__": "bytes",
                "encoding": "hex",
                "data": raw.hex(),
            }

        if isinstance(obj, Path):
            return str(obj)

        if isinstance(obj, dict):
            return {str(k): self._to_json_compatible(v) for k, v in obj.items()}

        if isinstance(obj, (list, tuple, set)):
            return [self._to_json_compatible(v) for v in obj]

        if isinstance(obj, (str, int, float, bool)):
            return obj

        return str(obj)

    # =========================================================================
    # Read-back helpers
    # =========================================================================
    def _decode_exif_value(self, tag_name: str, value: Any) -> Any:
        if isinstance(value, bytes):
            if tag_name == "UserComment":
                return self._decode_user_comment(value)
            try:
                return value.decode("utf-8")
            except UnicodeDecodeError:
                return {
                    "__type__": "bytes",
                    "encoding": "base64",
                    "data": base64.b64encode(value).decode("ascii"),
                }

        if isinstance(value, tuple):
            return list(value)

        return value

    def _decode_user_comment(self, value: bytes) -> str:
        """
        EXIF UserComment often starts with an encoding prefix.
        """
        prefixes = [
            b"ASCII\x00\x00\x00",
            b"UNICODE\x00",
            b"JIS\x00\x00\x00\x00\x00",
        ]

        for prefix in prefixes:
            if value.startswith(prefix):
                payload = value[len(prefix):]
                try:
                    return payload.decode("ascii", errors="replace")
                except Exception:
                    return payload.decode("utf-8", errors="replace")

        return value.decode("utf-8", errors="replace")

    # =========================================================================
    # Internal helpers
    # =========================================================================
    def _writer_info(self) -> Dict[str, Any]:
        return {
            "make": self.make,
            "model": self.model,
            "software": self.software,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        }

    def _normalize_timestamp_for_filename(self, value: Any) -> str:
        """
        Normalize numeric-like timestamp into a filesystem-friendly form.
        Example:
        334829.7313661 -> 334829731366
        """
        try:
            as_float = float(value)
            as_str = f"{as_float:.6f}".replace(".", "")
            return self._sanitize_filename_component(as_str)
        except (TypeError, ValueError):
            return self._sanitize_filename_component(str(value))

    def _sanitize_filename_component(self, value: str) -> str:
        value = value.strip()
        value = re.sub(r"[^A-Za-z0-9._-]+", "-", value)
        value = value.strip("-_.")
        return value or "unknown"

    def _safe_str(self, value: Any, default: str = "") -> str:
        if value is None:
            return default
        return str(value)

    def _safe_int(self, value: Any) -> Optional[int]:
        try:
            if value is None:
                return None
            return int(value)
        except (TypeError, ValueError):
            return None

    def _safe_float(self, value: Any) -> Optional[float]:
        try:
            if value is None:
                return None
            return float(value)
        except (TypeError, ValueError):
            return None
