/*
 * vl53l9_macos.c — Full native macOS (arm64) driver + ST transform pipeline
 * for VL53L9CX over the cx3-spider (STEVAL-EVK-U0I) USB 3.0 MIPI CSI-2 bridge.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "vl53l9.h"
#include "vl53l9_interface.h"
#include "vl53l9_platform.h"
#include "vl53l9_reg.h"
#include "vl53l9_transform.h"
#include "vl53l9_utils.h"

#include "media-c/buffer.h"
#include "media-c/memory.h"
#include "media-c/properties.h"
#include "media-c/property.h"
#include "media-c/stream_buffer.h"
#include "media-c/stream_buffers.h"
#include "media-c/value.h"

/* Forward declarations from cx3_macos.c */
typedef struct cx3_dev cx3_dev_t;

cx3_dev_t *cx3_macos_open(const char *wanted_serial);
void       cx3_macos_close(cx3_dev_t *d);
int        cx3_macos_cfg_write(cx3_dev_t *d, uint8_t data_type, uint8_t lanes,
                               uint32_t data_rate_bps, uint16_t width, uint16_t height,
                               uint32_t pixel_clk_hz, uint8_t bpp, uint8_t i2c_khz);
int        cx3_macos_clk_read(cx3_dev_t *d, uint32_t *out_hz);
int        cx3_macos_clk_write(cx3_dev_t *d, uint32_t freq_hz);
int        cx3_macos_sensor_reset(cx3_dev_t *d, int assert_reset);
int        cx3_macos_reg_read(cx3_dev_t *d, uint8_t addr8, uint16_t reg,
                              uint8_t *buf, uint32_t len);
int        cx3_macos_reg_write(cx3_dev_t *d, uint8_t addr8, uint16_t reg,
                               const uint8_t *buf, uint32_t len);
int        cx3_macos_stream_start(cx3_dev_t *d, uint32_t max_frame_bytes);
int        cx3_macos_stream_get_frame(cx3_dev_t *d, uint8_t *out_buf, uint32_t buf_cap,
                                      uint32_t *out_size, uint32_t *out_ts, int timeout_ms);
int        cx3_macos_stream_stop(cx3_dev_t *d);
void       cx3_macos_stream_diag(cx3_dev_t *d, uint32_t *xfers_rx, uint32_t *frames_ok,
                                 uint32_t *last_xfer_len, uint32_t *last_plen,
                                 uint16_t *last_flags, uint8_t *last_hdr0);

/* Mirror of cx3_sensor_cfg_t in cx3_macos.c (for readback diagnostics) */
typedef struct cx3_sensor_cfg_rb {
    uint32_t data_type;
    uint8_t  lanes;
    uint32_t data_rate_bps;
    uint16_t width;
    uint16_t height;
    uint32_t pixel_clk_hz;
    uint8_t  bpp;
    uint8_t  i2c_khz;
} cx3_sensor_cfg_rb_t;
int cx3_macos_cfg_read(cx3_dev_t *d, cx3_sensor_cfg_rb_t *out_cfg);

static uint32_t _env_u32(const char *name, uint32_t def) {
    const char *v = getenv(name);
    return (v && *v) ? (uint32_t)strtoul(v, NULL, 0) : def;
}
static int32_t _env_i32(const char *name, int32_t def) {
    const char *v = getenv(name);
    return (v && *v) ? (int32_t)strtol(v, NULL, 0) : def;
}

/* ── VL53L9 Platform Layer (routes register I/O to cx3-spider) ───────────── */

static inline cx3_dev_t *_dev_cx3(void *const p_dev) {
    vl53l9_device_t *d = (vl53l9_device_t *)p_dev;
    return d ? (cx3_dev_t *)d->bus : NULL;
}

static inline uint8_t _dev_addr8(void *const p_dev) {
    vl53l9_device_t *d = (vl53l9_device_t *)p_dev;
    /* d->address is 7-bit (0x29) -> 8-bit is 0x52 */
    return (d->address < 0x40) ? (uint8_t)(d->address << 1) : d->address;
}

int vl53l9_read(void *const p_dev, uint16_t address, uint8_t *p_values, uint32_t size) {
    cx3_dev_t *cx3 = _dev_cx3(p_dev);
    if (!cx3 || !p_values || size == 0) return VL53L9_ERROR_INVALID_PARAM;
    return (cx3_macos_reg_read(cx3, _dev_addr8(p_dev), address, p_values, size) == 0)
               ? VL53L9_ERROR_NONE
               : VL53L9_ERROR_PLATFORM;
}

int vl53l9_read_async(void *const p_dev, uint16_t address, volatile uint8_t *p_values, uint32_t size) {
    return vl53l9_read(p_dev, address, (uint8_t *)p_values, size);
}

int vl53l9_read8(void *const p_dev, uint16_t address, uint8_t *p_value) {
    return vl53l9_read(p_dev, address, p_value, 1);
}

int vl53l9_read16(void *const p_dev, uint16_t address, uint16_t *p_value) {
    return vl53l9_read(p_dev, address, (uint8_t *)p_value, 2);
}

int vl53l9_read32(void *const p_dev, uint16_t address, uint32_t *p_value) {
    return vl53l9_read(p_dev, address, (uint8_t *)p_value, 4);
}

int vl53l9_write(void *const p_dev, uint16_t address, uint8_t *p_values, uint32_t size) {
    cx3_dev_t *cx3 = _dev_cx3(p_dev);
    if (!cx3 || !p_values || size == 0) return VL53L9_ERROR_INVALID_PARAM;
    return (cx3_macos_reg_write(cx3, _dev_addr8(p_dev), address, p_values, size) == 0)
               ? VL53L9_ERROR_NONE
               : VL53L9_ERROR_PLATFORM;
}

int vl53l9_write8(void *const p_dev, uint16_t address, uint8_t value) {
    return vl53l9_write(p_dev, address, &value, 1);
}

int vl53l9_write16(void *const p_dev, uint16_t address, uint16_t value) {
    return vl53l9_write(p_dev, address, (uint8_t *)&value, 2);
}

int vl53l9_write32(void *const p_dev, uint16_t address, uint32_t value) {
    return vl53l9_write(p_dev, address, (uint8_t *)&value, 4);
}

int vl53l9_wait_ms(void *const p_dev, uint32_t delay_ms) {
    (void)p_dev;
    usleep(delay_ms * 1000U);
    return 0;
}

int vl53l9_get_config_vddio(void *const p_dev, vl53l9_vddio_t *voltage) {
    vl53l9_device_t *d = (vl53l9_device_t *)p_dev;
    *voltage = d->vddio;
    return VL53L9_ERROR_NONE;
}

int vl53l9_get_config_vdda(void *const p_dev, vl53l9_vdda_t *voltage) {
    vl53l9_device_t *d = (vl53l9_device_t *)p_dev;
    *voltage = d->vdda;
    return VL53L9_ERROR_NONE;
}

int vl53l9_get_config_ext_clock(void *const p_dev, uint32_t *ext_clock) {
    vl53l9_device_t *d = (vl53l9_device_t *)p_dev;
    *ext_clock = d->ext_clock;
    return VL53L9_ERROR_NONE;
}

/* ── ST Transform Helpers ────────────────────────────────────────────────── */

static void _free_cap_props(void *item) {
    properties_free(*(properties_t **)item, NULL);
}

static capabilities_t *_make_caps(uint16_t width, uint16_t height, const char *fmt) {
    property_t p_fmt = {"format", {.val.v_string = fmt, .tid = VTID_STRING}};
    property_t p_w   = {"width",  {.val.v_uint32 = width, .tid = VTID_UINT32}};
    property_t p_h   = {"height", {.val.v_uint32 = height, .tid = VTID_UINT32}};

    properties_t *props = properties_new(3);
    properties_add(props, &p_fmt);
    properties_add(props, &p_w);
    properties_add(props, &p_h);
    return capabilities_new_simple(&props);
}

static buffer_t _make_buf(uint32_t size) {
    memories_t *mems = memories_new(1);
    size_t aligned = ((size_t)size + 31U) & ~31U;
    if (aligned == 0) aligned = 32;
    void *ptr = NULL;
    posix_memalign(&ptr, 32, aligned);
    if (ptr) memset(ptr, 0, aligned);
    memory_t mem = {
        .data = ptr,
        .offset = 0,
        .size = size,
        .maxsize = aligned,
        .flags = MEM_FLAG_NONE,
    };
    memories_add(mems, &mem);
    return (buffer_t){.memories = mems, .nb = 1};
}

static void _free_buf(buffer_t *b) {
    if (!b || !b->memories) return;
    for (size_t i = 0; i < memories_size(b->memories); i++) {
        memory_t *m = memories_get(b->memories, i);
        if (m && m->data) free(m->data);
    }
    memories_free(b->memories, NULL);
    b->memories = NULL;
    b->nb = 0;
}

/* ── High-Level Session API ──────────────────────────────────────────────── */

typedef struct vl53l9_session {
    cx3_dev_t       *cx3;
    vl53l9_device_t  dev;
    vl53l9_profile_t profile;
    int              use_csi;
    uint8_t          csi_lanes;
    uint32_t         csi_rate_bps;

    uint16_t raw_buf_size;
    uint16_t csi_w;
    uint16_t csi_h;
    uint16_t out_w;
    uint16_t out_h;

    uint8_t  calib_data[VL53L9_CALIB_DATA_SIZE];
    uint8_t *csi_rx_buf;
    uint32_t csi_rx_cap;

    transform_t    *transform;
    stream_buffer_t sb_items[5];
    stream_buffers_t sb_list;
    int             streaming;
} vl53l9_session_t;

void vl53l9_session_close(vl53l9_session_t *s) {
    if (!s) return;
    if (s->streaming) {
        if (s->use_csi) {
            cx3_macos_stream_stop(s->cx3);
        }
        vl53l9_stop(&s->dev);
        s->streaming = 0;
    }
    if (s->transform) {
        transform_finalize(s->transform);
        transform_release(s->transform);
        vl53l9_transform_destroy(s->transform);
        s->transform = NULL;
    }
    for (int i = 0; i < 5; i++) {
        _free_buf(&s->sb_items[i].buffer);
    }
    free(s->csi_rx_buf);
    if (s->cx3) {
        cx3_macos_close(s->cx3);
        s->cx3 = NULL;
    }
    free(s);
}

vl53l9_session_t *vl53l9_session_open(int usecase_id, uint32_t fps,
                                      uint16_t exposure_ms_override,
                                      int csi_lanes, uint32_t csi_rate_bps,
                                      int use_csi, int *out_err) {
    if (out_err) *out_err = 0;
    vl53l9_session_t *s = (vl53l9_session_t *)calloc(1, sizeof(vl53l9_session_t));
    if (!s) {
        if (out_err) *out_err = -100;
        return NULL;
    }

    vl53l9_profile_t *base_prof = vl53l9_utils_get_profile((vl53l9_usecase_t)usecase_id);
    if (!base_prof) {
        if (out_err) *out_err = -101;
        free(s);
        return NULL;
    }
    s->profile = *base_prof;
    if (fps >= 1 && fps <= 100) {
        s->profile.frame_period_us = 1000000U / fps;
    }
    if (exposure_ms_override >= 1 && exposure_ms_override <= 30) {
        s->profile.exposure_ms = exposure_ms_override;
    }

    s->use_csi = use_csi ? 1 : 0;
    s->csi_lanes = (csi_lanes >= 1 && csi_lanes <= 4) ? (uint8_t)csi_lanes : 1;
    s->csi_rate_bps = (csi_rate_bps >= 100000000U) ? csi_rate_bps : 1000000000U;

    vl53l9_get_raw_buffer_size(s->profile.binning, s->profile.dss, &s->raw_buf_size);
    vl53l9_utils_get_csi_resolution(s->profile.binning, s->profile.dss, &s->csi_w, &s->csi_h);
    vl53l9_utils_get_frame_resolution(s->profile.binning, &s->out_w, &s->out_h);

    s->cx3 = cx3_macos_open(NULL);
    if (!s->cx3) {
        if (out_err) *out_err = -102;
        free(s);
        return NULL;
    }

    /* Configure CX3 MIPI CSI-2 receiver BEFORE setting sensor clock
     * so CX3 SysClk stays fixed while VL53L9 boots and locks its PLL.
     * Env overrides (for bring-up experiments): CX3_DT, CX3_H_ADJ, CX3_PIXCLK, CX3_B11 */
    /* Byte 0 is the Cypress CyU3PMipicsiDataFormat_t enum, not the MIPI DT:
     * 0x00 = RAW8 (0x26 = RGB565 and garbles lines; 0x2A is rejected with KO). */
    uint8_t  cx3_dt     = (uint8_t)_env_u32("CX3_DT", 0x00);
    int      cx3_h_adj  = (int)_env_i32("CX3_H_ADJ", 0);
    uint32_t cx3_pixclk = _env_u32("CX3_PIXCLK", 200000000U);
    uint8_t  cx3_b11    = (uint8_t)_env_u32("CX3_B11", 100);
    int r = cx3_macos_cfg_write(
        s->cx3,
        cx3_dt,              /* CX3 data format enum (0x00 = RAW8) */
        s->csi_lanes,        /* 1 MIPI lane */
        s->csi_rate_bps,     /* 1 Gbps (ST reference) */
        s->csi_w,            /* 100 */
        (uint16_t)((int)s->csi_h + cx3_h_adj), /* 149 (binning 2 w/ DSS) */
        cx3_pixclk,
        8,                   /* 8 bpp */
        cx3_b11
    );
    {
        cx3_sensor_cfg_rb_t rb;
        int rr = cx3_macos_cfg_read(s->cx3, &rb);
        fprintf(stderr, "[VL53L9] CX3 CFG2WR r=%d -> readback r=%d dt=0x%02X lanes=%u w=%u h=%u bpp=%u b11=%u\n",
                r, rr, rb.data_type, rb.lanes, rb.width, rb.height, rb.bpp, rb.i2c_khz);
    }

    /* Set ~12 MHz sensor ExtClk and read back exact frequency */
    uint32_t actual_clk = 12000000U;
    cx3_macos_clk_write(s->cx3, 12000000U);
    cx3_macos_clk_read(s->cx3, &actual_clk);

    /* Fresh hardware reset into READY_TO_BOOT */
    cx3_macos_sensor_reset(s->cx3, 1);
    usleep(10000);
    cx3_macos_sensor_reset(s->cx3, 0);
    usleep(25000);

    s->dev.bus = s->cx3;
    s->dev.bus_type = PLATFORM_BUS_I2C | (s->use_csi ? PLATFORM_BUS_CSI : 0);
    s->dev.address = VL53L9_DEFAULT_7BIT_ADDRESS;
    s->dev.vdda = VDDA_2V8;
    s->dev.vddio = VDDIO_1V8;
    s->dev.ext_clock = actual_clk;

    fprintf(stderr, "[VL53L9] Uploading 32 KB firmware patch & booting (ExtClk=%.4f MHz)...\n",
            actual_clk / 1e6);
    r = vl53l9_init(&s->dev);
    if (r != VL53L9_ERROR_NONE) {
        fprintf(stderr, "[VL53L9] vl53l9_init failed: %d\n", r);
        if (out_err) *out_err = r;
        vl53l9_session_close(s);
        return NULL;
    }

    fprintf(stderr, "[VL53L9] Reading 2332-byte factory OTP calibration...\n");
    r = vl53l9_get_calib_data(&s->dev, s->calib_data);
    if (r != VL53L9_ERROR_NONE) {
        fprintf(stderr, "[VL53L9] vl53l9_get_calib_data failed: %d\n", r);
        if (out_err) *out_err = r;
        vl53l9_session_close(s);
        return NULL;
    }

    r = vl53l9_utils_set_profile(&s->dev, &s->profile);
    if (r != 0) {
        fprintf(stderr, "[VL53L9] vl53l9_utils_set_profile failed: %d\n", r);
        if (out_err) *out_err = r;
        vl53l9_session_close(s);
        return NULL;
    }

    vl53l9_hw_config_t hw_cfg;
    r = vl53l9_get_hw_config(&s->dev, &hw_cfg);
    if (r != VL53L9_ERROR_NONE) {
        if (out_err) *out_err = r;
        vl53l9_session_close(s);
        return NULL;
    }

    if (s->use_csi) {
        hw_cfg.output_interface = VL53L9_OUTPUT_CSI2;
        hw_cfg.signaling_mode = true;
        hw_cfg.csi_data_rate = s->csi_rate_bps;
        hw_cfg.csi_virtual_channel = 0;
        hw_cfg.csi_status_line_force_width = false;
        hw_cfg.csi_status_line_datatype = 0x2A;
        hw_cfg.csi_frame_datatype = 0x2A;
        hw_cfg.csi_frame_height = s->csi_h - 1;
        hw_cfg.csi_frame_width = s->csi_w;
    } else {
        hw_cfg.output_interface = VL53L9_OUTPUT_I3C; /* I2C/I3C register frame buffer mode */
        hw_cfg.signaling_mode = true;
    }

    r = vl53l9_set_hw_config(&s->dev, hw_cfg);
    if (r != VL53L9_ERROR_NONE) {
        fprintf(stderr, "[VL53L9] vl53l9_set_hw_config failed: %d\n", r);
        if (out_err) *out_err = r;
        vl53l9_session_close(s);
        return NULL;
    }

    /* Setup ST vl53l9_transform pipeline */
    s->transform = vl53l9_transform_create();
    if (!s->transform || transform_initialize(s->transform) != 0) {
        if (out_err) *out_err = -200;
        vl53l9_session_close(s);
        return NULL;
    }

    const char *raw_fmt = (s->profile.dss == VL53L9_DSS_DISABLE) ? "3DMX" : "3DMD";
    capabilities_t *c_raw  = _make_caps(s->csi_w, s->csi_h, raw_fmt);
    capabilities_t *c_dep  = _make_caps(s->out_w, s->out_h, "ZF32");
    capabilities_t *c_refl = _make_caps(s->out_w, s->out_h, "RF32");
    capabilities_t *c_amp  = _make_caps(s->out_w, s->out_h, "AF32");
    capabilities_t *c_conf = _make_caps(s->out_w, s->out_h, "CF32");

    int tr_ok = 1;
    if (transform_set_stream_capabilities(s->transform, "raw", c_raw) != 0) tr_ok = 0;
    if (transform_set_stream_capabilities(s->transform, "depth", c_dep) != 0) tr_ok = 0;
    if (transform_set_stream_capabilities(s->transform, "reflectance", c_refl) != 0) tr_ok = 0;
    if (transform_set_stream_capabilities(s->transform, "amplitude", c_amp) != 0) tr_ok = 0;
    if (transform_set_stream_capabilities(s->transform, "confidence", c_conf) != 0) tr_ok = 0;

    capabilities_free(c_raw, _free_cap_props);
    capabilities_free(c_dep, _free_cap_props);
    capabilities_free(c_refl, _free_cap_props);
    capabilities_free(c_amp, _free_cap_props);
    capabilities_free(c_conf, _free_cap_props);

    if (!tr_ok ||
        transform_set_control(s->transform, "calib-buffer",
                              (value_t){.val.v_ptr = s->calib_data, .tid = VTID_POINTER}) != 0 ||
        transform_prepare(s->transform) != 0) {
        fprintf(stderr, "[VL53L9] transform pipeline setup failed\n");
        if (out_err) *out_err = -201;
        vl53l9_session_close(s);
        return NULL;
    }

    uint32_t out_bytes = (uint32_t)s->out_w * (uint32_t)s->out_h * sizeof(float);
    s->sb_items[0] = (stream_buffer_t){.name = "raw",         .buffer = _make_buf(s->raw_buf_size)};
    s->sb_items[1] = (stream_buffer_t){.name = "depth",       .buffer = _make_buf(out_bytes)};
    s->sb_items[2] = (stream_buffer_t){.name = "reflectance", .buffer = _make_buf(out_bytes)};
    s->sb_items[3] = (stream_buffer_t){.name = "amplitude",   .buffer = _make_buf(out_bytes)};
    s->sb_items[4] = (stream_buffer_t){.name = "confidence",  .buffer = _make_buf(out_bytes)};
    s->sb_list = (stream_buffers_t){
        .items = s->sb_items,
        .size = 5,
        .capacity = 5,
        .item_size = sizeof(stream_buffer_t),
    };

    s->csi_rx_cap = 65536;
    s->csi_rx_buf = (uint8_t *)calloc(1, s->csi_rx_cap);

    /* Arm CX3 USB3 Stream@0 receiver BEFORE starting VL53L9 MIPI transmitter */
    if (s->use_csi) {
        r = cx3_macos_stream_start(s->cx3, s->csi_rx_cap);
        if (r != 0) {
            fprintf(stderr, "[VL53L9] cx3_macos_stream_start failed: %d\n", r);
            if (out_err) *out_err = -202;
            vl53l9_session_close(s);
            return NULL;
        }
    }

    r = vl53l9_start(&s->dev);
    if (r != VL53L9_ERROR_NONE) {
        uint8_t fsm = 0;
        vl53l9_read8(&s->dev, VL53L9_REGADDR_SYSTEM_FSM, &fsm);
        if (fsm != 3) {
            fprintf(stderr, "[VL53L9] vl53l9_start failed: %d (FSM=%u)\n", r, fsm);
            if (out_err) *out_err = r;
            vl53l9_session_close(s);
            return NULL;
        }
    }
    s->streaming = 1;
    fprintf(stderr, "[VL53L9] Streaming online (%ux%u zones, mode=%s)!\n",
            s->out_w, s->out_h, s->use_csi ? "CSI2-USB3" : "I2C");
    return s;
}

void vl53l9_session_get_dims(vl53l9_session_t *s, uint16_t *out_w, uint16_t *out_h) {
    if (!s) return;
    if (out_w) *out_w = s->out_w;
    if (out_h) *out_h = s->out_h;
}

void vl53l9_session_stream_diag(vl53l9_session_t *s, uint32_t *xfers_rx, uint32_t *frames_ok,
                                uint32_t *last_xfer_len, uint32_t *last_plen,
                                uint16_t *last_flags, uint8_t *last_hdr0) {
    if (!s || !s->cx3) return;
    cx3_macos_stream_diag(s->cx3, xfers_rx, frames_ok, last_xfer_len, last_plen, last_flags, last_hdr0);
}

int vl53l9_session_grab(vl53l9_session_t *s,
                        float *depth_mm_out,
                        float *refl_out,
                        float *amp_out,
                        float *conf_out,
                        uint32_t *frame_counter_out,
                        float *temp_c_out,
                        int timeout_ms) {
    if (!s || !s->streaming) return -3;

    uint8_t *in_raw = buffer_get_data(&s->sb_items[0].buffer, 0);
    vl53l9_meta_t *meta_ptr = NULL;

    if (s->use_csi) {
        uint32_t rx_size = 0, rx_ts = 0;
        int r = cx3_macos_stream_get_frame(s->cx3, s->csi_rx_buf, s->csi_rx_cap,
                                           &rx_size, &rx_ts, timeout_ms);
        if (r != 0) return r;

        if (rx_size > s->csi_rx_cap) return -212;

        /* In RAW8 mode the CX3 zero-extends each byte into a 16-bit container
         * (100x149 -> 29800 B); keep the low bytes to recover the sensor frame. */
        uint32_t expected_csi = (uint32_t)s->csi_w * (uint32_t)s->csi_h;
        if (rx_size == 2u * expected_csi) {
            for (uint32_t i = 0; i < expected_csi; i++) s->csi_rx_buf[i] = s->csi_rx_buf[2u * i];
            rx_size = expected_csi;
        }
        if (rx_size != expected_csi) return -213;

        vl53l9_frame_t frame = {0};
        if (vl53l9_utils_parse_frame(s->csi_rx_buf, rx_size, &frame) != 0) {
            return -210;
        }
        if (vl53l9_utils_dump_csi_frame(&frame, in_raw, s->raw_buf_size) != 0) {
            return -211;
        }
        meta_ptr = (vl53l9_meta_t *)&in_raw[s->raw_buf_size - sizeof(vl53l9_meta_t)];
    } else {
        int waited = 0;
        uint8_t ready = 0;
        while (waited < timeout_ms) {
            if (vl53l9_poll_frame(&s->dev, &ready) == 0 && ready) break;
            usleep(2000);
            waited += 2;
        }
        if (!ready) return -7;
        int r = vl53l9_get_frame(&s->dev, in_raw, s->raw_buf_size);
        if (r != 0) return r;
        meta_ptr = (vl53l9_meta_t *)&in_raw[s->raw_buf_size - sizeof(vl53l9_meta_t)];
    }

    int r = transform_process_stream(s->transform, &s->sb_list);
    if (r != 0) return -220;

    size_t n_bytes = (size_t)s->out_w * (size_t)s->out_h * sizeof(float);
    if (depth_mm_out) memcpy(depth_mm_out, buffer_get_data(&s->sb_items[1].buffer, 0), n_bytes);
    if (refl_out)     memcpy(refl_out,     buffer_get_data(&s->sb_items[2].buffer, 0), n_bytes);
    if (amp_out)      memcpy(amp_out,      buffer_get_data(&s->sb_items[3].buffer, 0), n_bytes);
    if (conf_out)     memcpy(conf_out,     buffer_get_data(&s->sb_items[4].buffer, 0), n_bytes);

    if (meta_ptr) {
        if (frame_counter_out) *frame_counter_out = meta_ptr->frame_counter;
        if (temp_c_out)        *temp_c_out = (float)((int16_t)meta_ptr->temperature) / 256.0f;
    }
    return 0;
}
