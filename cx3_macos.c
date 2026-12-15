/*
 * cx3_macos.c — Native macOS (Apple Silicon / libusb-1.0) driver for ST's
 * cx3-spider (STEVAL-EVK-U0I / P4405C, VID 0x0553, PID 0x040A) USB3 bridge.
 *
 * Implements both:
 *   - Control@1 bulk command protocol (ID, VERSION, CFG2RD/WR, CLKRD/WR, NRST,
 *     IOSET/GET, I2CWRRD) for sensor bring-up and register I/O.
 *   - Stream@0 async USB3 bulk frame capture for high-rate MIPI CSI-2 streaming.
 */

#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <libusb.h>

#define CX3_VID 0x0553
#define CX3_PID 0x040A

#define CX3_PLL_DEFAULT_HZ 403200000U /* 0x18085800: 19.2 MHz * 21 */
#define CX3_CTRL_TIMEOUT_MS 300

enum {
    CMD_ID       = 0x01,
    CMD_VERSION  = 0x02,
    CMD_I2CWR    = 0x03,
    CMD_I2CRD    = 0x04,
    CMD_IOSET    = 0x05,
    CMD_IOGET    = 0x06,
    CMD_SPIWRRD  = 0x07,
    CMD_NRST     = 0x08,
    CMD_CFGWR    = 0x09,
    CMD_CFGRD    = 0x0A,
    CMD_CLKWR    = 0x0B,
    CMD_CLKRD    = 0x0C,
    CMD_I2CWRRD  = 0x0D,
    CMD_IOCFGWR  = 0x0E,
    CMD_IOCFGRD  = 0x0F,
    CMD_LOGLVLWR = 0x10,
    CMD_LOGLVLRD = 0x11,
    CMD_CFG2WR   = 0x12,
    CMD_CFG2RD   = 0x13,
    CMD_RESET    = 0x14,
};

static const char *k_keywords[21] = {
    NULL,
    "ID",       "VERSION",  "I2CWR",    "I2CRD",    "IOSET",
    "IOGET",    "SPIWRRD",  "NRST",     "CFGWR",    "CFGRD",
    "CLKWR",    "CLKRD",    "I2CWRRD",  "IOCFGWR",  "IOCFGRD",
    "LOGLVLWR", "LOGLVLRD", "CFG2WR",   "CFG2RD",   "RESET",
};

typedef struct cx3_sensor_cfg {
    uint32_t data_type;
    uint8_t  lanes;
    uint32_t data_rate_bps;
    uint16_t width;
    uint16_t height;
    uint32_t pixel_clk_hz;
    uint8_t  bpp;
    uint8_t  i2c_khz;
} cx3_sensor_cfg_t;

#define NUM_STREAM_TRANSFERS 8
#define STREAM_XFER_SIZE_DEFAULT (64 * 1024)
static int stream_xfer_size(void) {
    const char *v = getenv("CX3_XFER");
    long n = (v && *v) ? strtol(v, NULL, 0) : STREAM_XFER_SIZE_DEFAULT;
    if (n < 1024) n = 1024;
    if (n > 4 * 1024 * 1024) n = 4 * 1024 * 1024;
    return (int)n;
}
#define NUM_FRAME_SLOTS      4

typedef struct cx3_frame_slot {
    uint8_t *buf;
    uint32_t size;
    uint32_t timestamp;
    uint32_t next_seq;
    int      ready;
    int      error;
} cx3_frame_slot_t;

typedef struct cx3_dev {
    libusb_context       *ctx;
    libusb_device_handle *handle;
    pthread_mutex_t       ctrl_lock;

    int      ctrl_iface;
    uint8_t  ctrl_ep_out;
    uint8_t  ctrl_ep_in;

    int      stream_iface;
    uint8_t  stream_ep_in;
    int      stream_claimed;

    char     serial[64];
    uint8_t  board_id[8];
    uint8_t  fw_ver[3];
    uint32_t sys_clk_hz;
    uint32_t max_i2c_payload;
    cx3_sensor_cfg_t cfg;

    /* Streaming state */
    volatile int            streaming_active;
    volatile int            active_xfers;
    pthread_t               stream_thread;
    pthread_mutex_t         frame_lock;
    pthread_cond_t          frame_cond;
    uint32_t                max_frame_bytes;
    int                     write_slot;
    int                     read_slot;
    uint32_t                frames_ok;
    uint32_t                xfers_rx;
    uint32_t                last_xfer_len;
    uint32_t                last_plen;
    uint16_t                last_flags;
    uint8_t                 last_hdr0;
    cx3_frame_slot_t        slots[NUM_FRAME_SLOTS];
    struct libusb_transfer *xfers[NUM_STREAM_TRANSFERS];
    uint8_t                *xfer_bufs[NUM_STREAM_TRANSFERS];
} cx3_dev_t;

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

static int fw_at_least(const cx3_dev_t *d, uint8_t maj, uint8_t min, uint8_t pat) {
    if (d->fw_ver[0] != maj) return d->fw_ver[0] > maj;
    if (d->fw_ver[1] != min) return d->fw_ver[1] > min;
    return d->fw_ver[2] >= pat;
}

int cx3_macos_query(cx3_dev_t *d, int cmd_id,
                    const uint8_t *tx_buf, uint16_t tx_len,
                    uint8_t *rx_buf, uint16_t rx_len) {
    if (!d || cmd_id < 1 || cmd_id > 20) return -3;

    uint8_t req[4112];
    int req_len = 0;

    if (cmd_id > 2 && fw_at_least(d, 1, 8, 0)) {
        if ((size_t)tx_len + 4 > sizeof(req)) return -3;
        req[0] = 0x23; /* '#' */
        req[1] = (uint8_t)cmd_id;
        req[2] = (uint8_t)((tx_len >> 8) & 0xFF);
        req[3] = (uint8_t)(tx_len & 0xFF);
        if (tx_len > 0 && tx_buf) {
            memcpy(&req[4], tx_buf, tx_len);
        }
        req_len = (int)tx_len + 4;
    } else {
        const char *kw = k_keywords[cmd_id];
        size_t kw_len = strlen(kw);
        if (kw_len + (size_t)tx_len * 3 + 3 > sizeof(req)) return -3;
        memcpy(req, kw, kw_len);
        size_t pos = kw_len;
        static const char hex[] = "0123456789ABCDEF";
        for (uint16_t i = 0; i < tx_len; i++) {
            req[pos++] = ' ';
            req[pos++] = hex[(tx_buf[i] >> 4) & 0xF];
            req[pos++] = hex[tx_buf[i] & 0xF];
        }
        req[pos++] = '\r';
        req[pos++] = '\n';
        req[pos] = '\0';
        req_len = (int)pos;
    }

    uint8_t ans[4112];
    int ret_code = -8;

    pthread_mutex_lock(&d->ctrl_lock);
    for (int attempt = 0; attempt < 2; attempt++) {
        if (attempt > 0) {
            libusb_clear_halt(d->handle, d->ctrl_ep_in);
        }
        int xfer = 0;
        int r = libusb_bulk_transfer(d->handle, d->ctrl_ep_out, req, req_len,
                                     &xfer, CX3_CTRL_TIMEOUT_MS);
        if (r != 0 || xfer == 0) {
            ret_code = -6;
            continue;
        }
        int ans_len = 0;
        r = libusb_bulk_transfer(d->handle, d->ctrl_ep_in, ans,
                                 (int)sizeof(ans) - 1, &ans_len, CX3_CTRL_TIMEOUT_MS);
        if (r != 0 || ans_len <= 0) {
            ret_code = -7;
            continue;
        }
        ans[ans_len] = '\0';

        if (ans[0] == 0x23) {
            /* Binary answer: '#' <status> <payload...> */
            if (ans[1] != 0x00) {
                ret_code = -(100 + (int)ans[1]);
                break; /* Explicit device NACK/error, don't retry */
            }
            if (ans_len != (int)rx_len + 2) {
                ret_code = -8;
                continue;
            }
            if (rx_len > 0 && rx_buf) {
                memcpy(rx_buf, &ans[2], rx_len);
            }
            ret_code = 0;
            break;
        } else if (ans_len >= 2 && ans[0] == 'O' && ans[1] == 'K') {
            if (rx_len == 0) {
                ret_code = 0;
                break;
            }
            const char *p = (const char *)&ans[2];
            int ok = 1;
            for (uint16_t i = 0; i < rx_len; i++) {
                if (*p != ' ') { ok = 0; break; }
                int hi = hex_val(p[1]);
                int lo = hex_val(p[2]);
                if (hi < 0 || lo < 0) { ok = 0; break; }
                if (rx_buf) rx_buf[i] = (uint8_t)((hi << 4) | lo);
                p += 3;
            }
            if (ok) {
                ret_code = 0;
                break;
            }
            ret_code = -8;
        } else if (ans_len >= 2 && ans[0] == 'K' && ans[1] == 'O') {
            if (getenv("CX3_DEBUG")) {
                fprintf(stderr, "[cx3] cmd '%.*s' -> answer '%s'\n", req_len - 2, (const char *)req, (const char *)ans);
            }
            ret_code = -109; /* Explicit KO / I2C NACK */
            break;
        } else {
            ret_code = -8;
        }
    }
    pthread_mutex_unlock(&d->ctrl_lock);
    return ret_code;
}

int cx3_macos_cfg_read(cx3_dev_t *d, cx3_sensor_cfg_t *out_cfg) {
    if (!d) return -3;
    uint8_t raw[12] = {0};
    int cmd = fw_at_least(d, 1, 6, 2) ? CMD_CFG2RD : CMD_CFGRD;
    int r = cx3_macos_query(d, cmd, NULL, 0, raw, 12);
    if (r != 0) return r;

    d->cfg.data_type = raw[0];
    d->cfg.lanes     = raw[1];
    uint32_t word = ((uint32_t)raw[2] << 24) | ((uint32_t)raw[3] << 16) |
                    ((uint32_t)raw[4] << 8)  | (uint32_t)raw[5];
    if (cmd == CMD_CFG2RD) {
        d->sys_clk_hz = word;
    } else {
        d->cfg.data_rate_bps = word;
        double est = (double)(d->cfg.lanes * word) * 0.125;
        if (est > 100800000.0) est = 100800000.0;
        d->sys_clk_hz = (uint32_t)est;
    }
    d->cfg.width   = ((uint16_t)raw[6] << 8) | raw[7];
    d->cfg.height  = ((uint16_t)raw[8] << 8) | raw[9];
    d->cfg.bpp     = raw[10];
    d->cfg.i2c_khz = raw[11];

    if (out_cfg) *out_cfg = d->cfg;
    return 0;
}

int cx3_macos_cfg_write(cx3_dev_t *d, uint8_t data_type, uint8_t lanes,
                        uint32_t data_rate_bps, uint16_t width, uint16_t height,
                        uint32_t pixel_clk_hz, uint8_t bpp, uint8_t i2c_khz) {
    if (!d) return -3;
    uint8_t raw[12];
    raw[0] = data_type;
    raw[1] = lanes;
    int cmd;
    if (fw_at_least(d, 1, 6, 2)) {
        cmd = CMD_CFG2WR;
        double mipi_bytes_s = (2.0 * (double)lanes * (double)data_rate_bps) * 0.0625;
        double pix_bytes_s  = ((double)bpp * (double)pixel_clk_hz) * 0.0625;
        double target = (mipi_bytes_s > pix_bytes_s) ? pix_bytes_s : mipi_bytes_s;
        int32_t sys_clk = (int32_t)target - 1000000;
        if (sys_clk < 20000000) sys_clk = 20000000;
        if (sys_clk > 100800000) sys_clk = 100800000;
        d->sys_clk_hz = (uint32_t)sys_clk;
        raw[2] = (uint8_t)((d->sys_clk_hz >> 24) & 0xFF);
        raw[3] = (uint8_t)((d->sys_clk_hz >> 16) & 0xFF);
        raw[4] = (uint8_t)((d->sys_clk_hz >> 8) & 0xFF);
        raw[5] = (uint8_t)(d->sys_clk_hz & 0xFF);
    } else {
        cmd = CMD_CFGWR;
        raw[2] = (uint8_t)((data_rate_bps >> 24) & 0xFF);
        raw[3] = (uint8_t)((data_rate_bps >> 16) & 0xFF);
        raw[4] = (uint8_t)((data_rate_bps >> 8) & 0xFF);
        raw[5] = (uint8_t)(data_rate_bps & 0xFF);
    }
    raw[6]  = (uint8_t)((width >> 8) & 0xFF);
    raw[7]  = (uint8_t)(width & 0xFF);
    raw[8]  = (uint8_t)((height >> 8) & 0xFF);
    raw[9]  = (uint8_t)(height & 0xFF);
    raw[10] = bpp;
    raw[11] = i2c_khz;

    int r = cx3_macos_query(d, cmd, raw, 12, NULL, 0);
    if (r == 0) {
        d->cfg.data_type     = data_type;
        d->cfg.lanes         = lanes;
        d->cfg.data_rate_bps = data_rate_bps;
        d->cfg.width         = width;
        d->cfg.height        = height;
        d->cfg.pixel_clk_hz  = pixel_clk_hz;
        d->cfg.bpp           = bpp;
        d->cfg.i2c_khz       = i2c_khz;
    }
    return r;
}

int cx3_macos_clk_read(cx3_dev_t *d, uint32_t *out_hz) {
    if (!d || !out_hz) return -3;
    uint8_t raw[3] = {0};
    int r = cx3_macos_query(d, CMD_CLKRD, NULL, 0, raw, 3);
    if (r != 0) return r;
    if (raw[2] == 0) {
        *out_hz = 0;
        return 0;
    }
    uint32_t pll = (fw_at_least(d, 1, 6, 2) && d->sys_clk_hz > 0)
                       ? (d->sys_clk_hz << 2)
                       : CX3_PLL_DEFAULT_HZ;
    uint32_t presc = 8U >> (raw[0] & 3U);
    if (presc == 0) presc = 1;
    uint32_t div = (uint32_t)raw[1] + (uint32_t)raw[2] + 2U;
    *out_hz = (pll / presc) / div;
    return 0;
}

int cx3_macos_clk_write(cx3_dev_t *d, uint32_t freq_hz) {
    if (!d) return -3;
    uint8_t raw[3] = {0, 0, 0};
    if (freq_hz > 0) {
        uint32_t pll = (fw_at_least(d, 1, 6, 2) && d->sys_clk_hz > 0)
                           ? (d->sys_clk_hz << 2)
                           : CX3_PLL_DEFAULT_HZ;
        double n_f = ((double)pll / (double)freq_hz) * 0.5 - 2.0;
        int n = (int)llround(n_f);
        if (n < 2) n = 2;
        if (n > 510) n = 510;
        int h1 = n / 2;
        int h2 = n - h1;
        raw[0] = 2; /* prescaler = 8 >> 2 = 2 */
        raw[1] = (uint8_t)h1;
        raw[2] = (uint8_t)h2;
    }
    return cx3_macos_query(d, CMD_CLKWR, raw, 3, NULL, 0);
}

int cx3_macos_sensor_reset(cx3_dev_t *d, int assert_reset) {
    if (!d) return -3;
    /* In CX3 firmware, NRST payload is pin level: 0 = reset asserted (LOW), 1 = awake (HIGH) */
    uint8_t level = assert_reset ? 0 : 1;
    return cx3_macos_query(d, CMD_NRST, &level, 1, NULL, 0);
}

int cx3_macos_gpio_read(cx3_dev_t *d, uint8_t pin, uint8_t *out_val) {
    if (!d || !out_val) return -3;
    return cx3_macos_query(d, CMD_IOGET, &pin, 1, out_val, 1);
}

int cx3_macos_gpio_write(cx3_dev_t *d, uint8_t pin, uint8_t val) {
    if (!d) return -3;
    uint8_t raw[2] = {pin, val};
    return cx3_macos_query(d, CMD_IOSET, raw, 2, NULL, 0);
}

int cx3_macos_gpio_cfg_write(cx3_dev_t *d, uint8_t pin, uint8_t mode) {
    if (!d) return -3;
    uint8_t raw[2] = {pin, mode};
    return cx3_macos_query(d, CMD_IOCFGWR, raw, 2, NULL, 0);
}

int cx3_macos_i2c_write_read(cx3_dev_t *d, uint8_t addr8,
                             const uint8_t *wr_buf, uint16_t wr_len,
                             uint8_t *rd_buf, uint16_t rd_len) {
    if (!d) return -3;
    if (wr_len == 0 && rd_len == 0) return -3;
    if ((size_t)wr_len + 3 > 4096) return -3;

    uint8_t tx[4096];
    tx[0] = (uint8_t)((rd_len >> 8) & 0xFF);
    tx[1] = (uint8_t)(rd_len & 0xFF);
    tx[2] = addr8;
    if (wr_len > 0 && wr_buf) {
        memcpy(&tx[3], wr_buf, wr_len);
    }
    return cx3_macos_query(d, CMD_I2CWRRD, tx, (uint16_t)(wr_len + 3), rd_buf, rd_len);
}

/* High-level 16-bit register helpers (big-endian register index, chunked bursts) */
int cx3_macos_reg_read(cx3_dev_t *d, uint8_t addr8, uint16_t reg,
                       uint8_t *buf, uint32_t len) {
    if (!d || !buf || len == 0) return -3;
    uint32_t chunk_max = d->max_i2c_payload ? d->max_i2c_payload : 256;
    uint32_t offset = 0;
    while (offset < len) {
        uint32_t n = len - offset;
        if (n > chunk_max) n = chunk_max;
        uint16_t cur_reg = (uint16_t)(reg + offset);
        uint8_t reg_be[2] = {(uint8_t)(cur_reg >> 8), (uint8_t)(cur_reg & 0xFF)};
        int r = cx3_macos_i2c_write_read(d, addr8, reg_be, 2, &buf[offset], (uint16_t)n);
        if (r != 0) return r;
        offset += n;
    }
    return 0;
}

int cx3_macos_reg_write(cx3_dev_t *d, uint8_t addr8, uint16_t reg,
                        const uint8_t *buf, uint32_t len) {
    if (!d || !buf || len == 0) return -3;
    uint32_t chunk_max = d->max_i2c_payload ? d->max_i2c_payload : 256;
    if (chunk_max > 2) chunk_max -= 2; /* leave room for 2-byte register address */
    uint32_t offset = 0;
    uint8_t tmp[1030];
    while (offset < len) {
        uint32_t n = len - offset;
        if (n > chunk_max) n = chunk_max;
        uint16_t cur_reg = (uint16_t)(reg + offset);
        tmp[0] = (uint8_t)(cur_reg >> 8);
        tmp[1] = (uint8_t)(cur_reg & 0xFF);
        memcpy(&tmp[2], &buf[offset], n);
        int r = cx3_macos_i2c_write_read(d, addr8, tmp, (uint16_t)(n + 2), NULL, 0);
        if (r != 0) return r;
        offset += n;
    }
    return 0;
}

/* ── Stream@0 Async Bulk Capture (for Step 3) ─────────────────────────────── */

static void LIBUSB_CALL stream_xfer_cb(struct libusb_transfer *xfer) {
    cx3_dev_t *d = (cx3_dev_t *)xfer->user_data;
    if (!d) return;

    pthread_mutex_lock(&d->frame_lock);
    cx3_frame_slot_t *slot = &d->slots[d->write_slot];

    if (getenv("CX3_DEBUG")) {
        static int n_dbg = 0;
        const char *dump = getenv("CX3_DUMP");
        if (dump && n_dbg < 40 && xfer->actual_length > 0) {
            FILE *fp = fopen(dump, "ab");
            if (fp) {
                uint32_t len = (uint32_t)xfer->actual_length;
                fwrite(&len, 4, 1, fp);
                fwrite(xfer->buffer, 1, len, fp);
                fclose(fp);
            }
        }
        if (n_dbg < 40) {
            n_dbg++;
            const uint8_t *b = xfer->buffer;
            if (n_dbg <= 6) {
                fprintf(stderr, "[cx3] xfer status=%d len=%d", xfer->status, xfer->actual_length);
                for (int k = 0; k < 32 && k < xfer->actual_length; k++) fprintf(stderr, "%s%02x", k ? " " : " : ", b[k]);
                fprintf(stderr, "\n");
            }
        }
    }

    if (xfer->status == LIBUSB_TRANSFER_COMPLETED && xfer->actual_length > 0) {
        d->xfers_rx++;
        d->last_xfer_len = (uint32_t)xfer->actual_length;
        const uint8_t *p = xfer->buffer;
        d->last_hdr0 = p[0];
        const uint8_t *end = p + xfer->actual_length;
        while (p + 16 <= end) {
            if (p[0] != 0x10) {
                slot->next_seq = 0;
                slot->size = 0;
                break;
            }
            uint16_t flags = (uint16_t)p[4] | ((uint16_t)p[5] << 8);
            uint16_t seq   = (uint16_t)p[6] | ((uint16_t)p[7] << 8);
            uint32_t ts    = (uint32_t)p[8] | ((uint32_t)p[9] << 8) |
                             ((uint32_t)p[10] << 16) | ((uint32_t)p[11] << 24);
            uint32_t plen  = (uint32_t)p[12] | ((uint32_t)p[13] << 8) |
                             ((uint32_t)p[14] << 16) | ((uint32_t)p[15] << 24);
            d->last_flags = flags;
            d->last_plen = plen;

            if (seq != slot->next_seq) {
                slot->next_seq = 0;
                slot->size = 0;
                if (seq != 0) {
                    p += 32 + plen;
                    continue;
                }
            }
            if (seq == 0) {
                slot->size = 0;
                slot->timestamp = ts;
                slot->error = 0;
            }
            if (p + 16 + plen > end) {
                slot->next_seq = 0;
                slot->size = 0;
                break;
            }
            if (slot->size + plen <= d->max_frame_bytes) {
                memcpy(&slot->buf[slot->size], p + 16, plen);
                slot->size += plen;
            } else {
                slot->error = -12;
            }

            if (flags & 0x04) {
                /* EOF reached */
                slot->ready = 1;
                slot->next_seq = 0;
                d->frames_ok++;
                d->write_slot = (d->write_slot + 1) % NUM_FRAME_SLOTS;
                d->slots[d->write_slot].ready = 0;
                d->slots[d->write_slot].size = 0;
                d->slots[d->write_slot].next_seq = 0;
                pthread_cond_broadcast(&d->frame_cond);
                p += 32 + plen;
            } else {
                slot->next_seq++;
                p += 32 + plen; /* matches 0x20 + plen stride in cx3_stream_async_cb */
            }
        }
    }

    if (d->streaming_active && xfer->status != LIBUSB_TRANSFER_CANCELLED &&
        xfer->status != LIBUSB_TRANSFER_NO_DEVICE) {
        if (libusb_submit_transfer(xfer) != 0) {
            d->active_xfers--;
        }
    } else {
        d->active_xfers--;
    }
    pthread_mutex_unlock(&d->frame_lock);
}

static void *stream_event_loop(void *arg) {
    cx3_dev_t *d = (cx3_dev_t *)arg;
    struct timeval tv = {0, 100000}; /* 100 ms */
    while (d->streaming_active || d->active_xfers > 0) {
        libusb_handle_events_timeout(d->ctx, &tv);
    }
    return NULL;
}

int cx3_macos_stream_start(cx3_dev_t *d, uint32_t max_frame_bytes) {
    if (!d || d->stream_iface < 0 || d->stream_ep_in == 0) return -4;
    if (d->streaming_active) return 0;

    if (!d->stream_claimed) {
        int r = libusb_claim_interface(d->handle, d->stream_iface);
        if (r != 0) return -5;
        d->stream_claimed = 1;
    }
    libusb_clear_halt(d->handle, d->stream_ep_in);

    if (max_frame_bytes < 65536) max_frame_bytes = 65536;
    d->max_frame_bytes = max_frame_bytes;
    d->write_slot = 0;
    d->read_slot = 0;
    d->frames_ok = 0;

    for (int i = 0; i < NUM_FRAME_SLOTS; i++) {
        free(d->slots[i].buf);
        d->slots[i].buf = (uint8_t *)calloc(1, max_frame_bytes);
        d->slots[i].size = 0;
        d->slots[i].next_seq = 0;
        d->slots[i].ready = 0;
        d->slots[i].error = 0;
    }

    d->streaming_active = 1;
    d->active_xfers = 0;

    int xfer_size = stream_xfer_size();
    for (int i = 0; i < NUM_STREAM_TRANSFERS; i++) {
        d->xfer_bufs[i] = (uint8_t *)malloc((size_t)xfer_size);
        d->xfers[i] = libusb_alloc_transfer(0);
        libusb_fill_bulk_transfer(d->xfers[i], d->handle, d->stream_ep_in,
                                  d->xfer_bufs[i], xfer_size,
                                  stream_xfer_cb, d, 1000);
        if (libusb_submit_transfer(d->xfers[i]) == 0) {
            d->active_xfers++;
        }
    }

    pthread_create(&d->stream_thread, NULL, stream_event_loop, d);
    return 0;
}

int cx3_macos_stream_get_frame(cx3_dev_t *d, uint8_t *out_buf, uint32_t buf_cap,
                               uint32_t *out_size, uint32_t *out_ts, int timeout_ms) {
    if (!d || !out_buf || !out_size) return -3;
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += timeout_ms / 1000;
    ts.tv_nsec += (long)(timeout_ms % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) {
        ts.tv_sec += 1;
        ts.tv_nsec -= 1000000000L;
    }

    pthread_mutex_lock(&d->frame_lock);
    while (!d->slots[d->read_slot].ready && d->streaming_active) {
        if (pthread_cond_timedwait(&d->frame_cond, &d->frame_lock, &ts) != 0) {
            break;
        }
    }
    cx3_frame_slot_t *slot = &d->slots[d->read_slot];
    if (!slot->ready) {
        pthread_mutex_unlock(&d->frame_lock);
        return -7; /* timeout */
    }
    int err = slot->error;
    uint32_t cp = (slot->size <= buf_cap) ? slot->size : buf_cap;
    memcpy(out_buf, slot->buf, cp);
    *out_size = slot->size;
    if (out_ts) *out_ts = slot->timestamp;
    slot->ready = 0;
    d->read_slot = (d->read_slot + 1) % NUM_FRAME_SLOTS;
    pthread_mutex_unlock(&d->frame_lock);
    return err;
}

int cx3_macos_stream_stop(cx3_dev_t *d) {
    if (!d || !d->streaming_active) return 0;
    d->streaming_active = 0;
    for (int i = 0; i < NUM_STREAM_TRANSFERS; i++) {
        if (d->xfers[i]) libusb_cancel_transfer(d->xfers[i]);
    }
    pthread_join(d->stream_thread, NULL);
    for (int i = 0; i < NUM_STREAM_TRANSFERS; i++) {
        if (d->xfers[i]) {
            libusb_free_transfer(d->xfers[i]);
            d->xfers[i] = NULL;
        }
        free(d->xfer_bufs[i]);
        d->xfer_bufs[i] = NULL;
    }
    if (d->stream_claimed) {
        libusb_release_interface(d->handle, d->stream_iface);
        d->stream_claimed = 0;
    }
    return 0;
}

void cx3_macos_stream_diag(cx3_dev_t *d, uint32_t *xfers_rx, uint32_t *frames_ok,
                           uint32_t *last_xfer_len, uint32_t *last_plen,
                           uint16_t *last_flags, uint8_t *last_hdr0) {
    if (!d) return;
    if (xfers_rx)      *xfers_rx = d->xfers_rx;
    if (frames_ok)     *frames_ok = d->frames_ok;
    if (last_xfer_len) *last_xfer_len = d->last_xfer_len;
    if (last_plen)     *last_plen = d->last_plen;
    if (last_flags)    *last_flags = d->last_flags;
    if (last_hdr0)     *last_hdr0 = d->last_hdr0;
}

/* ── Open / Close / Info ─────────────────────────────────────────────────── */

cx3_dev_t *cx3_macos_open(const char *wanted_serial) {
    cx3_dev_t *d = (cx3_dev_t *)calloc(1, sizeof(cx3_dev_t));
    if (!d) return NULL;
    d->ctrl_iface = -1;
    d->stream_iface = -1;
    pthread_mutex_init(&d->ctrl_lock, NULL);
    pthread_mutex_init(&d->frame_lock, NULL);
    pthread_cond_init(&d->frame_cond, NULL);

    if (libusb_init(&d->ctx) != 0) {
        free(d);
        return NULL;
    }

    libusb_device **list = NULL;
    ssize_t cnt = libusb_get_device_list(d->ctx, &list);
    libusb_device *matched_dev = NULL;

    for (ssize_t i = 0; i < cnt; i++) {
        struct libusb_device_descriptor desc;
        if (libusb_get_device_descriptor(list[i], &desc) != 0) continue;
        if (desc.idVendor != CX3_VID || desc.idProduct != CX3_PID) continue;

        libusb_device_handle *h = NULL;
        if (libusb_open(list[i], &h) != 0) continue;

        char ser[64] = {0};
        if (desc.iSerialNumber > 0) {
            libusb_get_string_descriptor_ascii(h, desc.iSerialNumber,
                                               (unsigned char *)ser, sizeof(ser));
        }
        if (wanted_serial && wanted_serial[0] != '\0' && strcmp(ser, wanted_serial) != 0) {
            libusb_close(h);
            continue;
        }
        d->handle = h;
        strncpy(d->serial, ser, sizeof(d->serial) - 1);
        matched_dev = list[i];
        break;
    }

    if (!d->handle || !matched_dev) {
        if (list) libusb_free_device_list(list, 1);
        libusb_exit(d->ctx);
        free(d);
        return NULL;
    }

    /* Discover Control and Stream interfaces & endpoints */
    struct libusb_config_descriptor *cfg = NULL;
    if (libusb_get_active_config_descriptor(matched_dev, &cfg) != 0) {
        libusb_get_config_descriptor(matched_dev, 0, &cfg);
    }
    if (cfg) {
        for (int i = 0; i < cfg->bNumInterfaces; i++) {
            const struct libusb_interface *ifc = &cfg->interface[i];
            for (int a = 0; a < ifc->num_altsetting; a++) {
                const struct libusb_interface_descriptor *alt = &ifc->altsetting[a];
                char iname[64] = {0};
                if (alt->iInterface > 0) {
                    libusb_get_string_descriptor_ascii(
                        d->handle, alt->iInterface, (unsigned char *)iname, sizeof(iname));
                }
                if (strcmp(iname, "Control") == 0 ||
                    (iname[0] == '\0' && alt->bInterfaceNumber == 1)) {
                    d->ctrl_iface = alt->bInterfaceNumber;
                    for (int e = 0; e < alt->bNumEndpoints; e++) {
                        uint8_t ep = alt->endpoint[e].bEndpointAddress;
                        if (ep & 0x80) d->ctrl_ep_in = ep;
                        else           d->ctrl_ep_out = ep;
                    }
                } else if (strcmp(iname, "Stream") == 0 ||
                           (iname[0] == '\0' && alt->bInterfaceNumber == 0)) {
                    d->stream_iface = alt->bInterfaceNumber;
                    for (int e = 0; e < alt->bNumEndpoints; e++) {
                        uint8_t ep = alt->endpoint[e].bEndpointAddress;
                        if (ep & 0x80) d->stream_ep_in = ep;
                    }
                }
            }
        }
        libusb_free_config_descriptor(cfg);
    }
    libusb_free_device_list(list, 1);

    if (d->ctrl_iface < 0 || libusb_claim_interface(d->handle, d->ctrl_iface) != 0) {
        libusb_close(d->handle);
        libusb_exit(d->ctx);
        free(d);
        return NULL;
    }

    /* Query ID & FW Version */
    if (cx3_macos_query(d, CMD_ID, NULL, 0, d->board_id, 8) != 0 ||
        cx3_macos_query(d, CMD_VERSION, NULL, 0, d->fw_ver, 3) != 0) {
        libusb_release_interface(d->handle, d->ctrl_iface);
        libusb_close(d->handle);
        libusb_exit(d->ctx);
        free(d);
        return NULL;
    }

    if (fw_at_least(d, 1, 8, 0))      d->max_i2c_payload = 1024;
    else if (fw_at_least(d, 1, 7, 2)) d->max_i2c_payload = 256;
    else                              d->max_i2c_payload = 128;

    /* Populate current sys_clk_hz & CSI/I2C settings without modifying hardware */
    cx3_macos_cfg_read(d, NULL);

    return d;
}

void cx3_macos_get_info(cx3_dev_t *d, char *serial_out, int serial_cap,
                        uint8_t *id_out8, uint8_t *fw_out3, uint32_t *sys_clk_out,
                        uint32_t *max_payload_out) {
    if (!d) return;
    if (serial_out && serial_cap > 0) {
        strncpy(serial_out, d->serial, (size_t)serial_cap - 1);
        serial_out[serial_cap - 1] = '\0';
    }
    if (id_out8) memcpy(id_out8, d->board_id, 8);
    if (fw_out3) memcpy(fw_out3, d->fw_ver, 3);
    if (sys_clk_out) *sys_clk_out = d->sys_clk_hz;
    if (max_payload_out) *max_payload_out = d->max_i2c_payload;
}

void cx3_macos_close(cx3_dev_t *d) {
    if (!d) return;
    cx3_macos_stream_stop(d);
    for (int i = 0; i < NUM_FRAME_SLOTS; i++) {
        free(d->slots[i].buf);
    }
    if (d->handle) {
        if (d->ctrl_iface >= 0) {
            libusb_release_interface(d->handle, d->ctrl_iface);
        }
        libusb_close(d->handle);
    }
    if (d->ctx) {
        libusb_exit(d->ctx);
    }
    pthread_mutex_destroy(&d->ctrl_lock);
    pthread_mutex_destroy(&d->frame_lock);
    pthread_cond_destroy(&d->frame_cond);
    free(d);
}
