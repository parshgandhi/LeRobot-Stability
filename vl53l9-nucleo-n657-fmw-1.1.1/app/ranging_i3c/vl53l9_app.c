/**
 ******************************************************************************
 * @file    vl53l9_app.c
 * @author  IMD Software Team
 ******************************************************************************
 * @attention
 *
 * Copyright (c) 2026 STMicroelectronics.
 * All rights reserved.
 *
 * This software is licensed under terms that can be found in the LICENSE file
 * in the root directory of this software component.
 * If no LICENSE file comes with this software, it is provided AS-IS.
 *
 ******************************************************************************
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "media-c/stream_buffers.h"
#include "vl53l9.h"
#include "vl53l9_app_common.h"
#include "vl53l9_app_conf.h"
#include "vl53l9_device_conf.h"
#include "vl53l9_interface.h"
#include "vl53l9_transform.h"
#include "vl53l9_utils.h"

#if defined(STM32N657xx)
#include "stm32n6xx.h" /* for SCB_InvalidateDCache_by_Addr */
#endif

#if (CONF_DISPLAY_FRAME == 1)
__attribute__((aligned(32))) __attribute__((
    section(".psram_section"))) volatile uint8_t g_lcd_layer_depth[CONF_LAYER_Y_MAX_SIZE * CONF_LAYER_X_MAX_SIZE];
#if (CONF_REFLECTANCE == 1)
__attribute__((aligned(32))) __attribute__((
    section(".psram_section"))) volatile uint8_t g_lcd_layer_refl[CONF_LAYER_Y_MAX_SIZE * CONF_LAYER_X_MAX_SIZE];
#endif
#endif

void vl53l9_app() {

    int ret;
    transform_t *p_transform = vl53l9_transform_create();
    vl53l9_device_t *p_dev = vl53l9_get_device(CONF_DEVICE_ID);
    vl53l9_profile_t *p_profile = vl53l9_utils_get_profile(CONF_USECASE);

    uint16_t raw_buffer_size, frame_buffer_size; /* bytes */
    uint16_t in_width, in_height;                /* pixels */
    uint16_t out_width, out_height;              /* pixels */

    vl53l9_get_raw_buffer_size(p_profile->binning, p_profile->dss, &raw_buffer_size);
    vl53l9_utils_get_i3c_resolution(p_profile->binning, p_profile->dss, &in_width, &in_height);
    vl53l9_utils_get_frame_resolution(p_profile->binning, &out_width, &out_height);
    frame_buffer_size = out_width * out_height * sizeof(float);

    /* perform sensor and bus reset */
    platform_power_reset(CONF_DEVICE_ID);
    platform_assign_dynamic_address();

    /* initialize sensor and retrieve calibration data */
    ret = vl53l9_init(p_dev);
    if (ret) {
        vl53l9_app_handle_error();
    }

    uint8_t calib_data[VL53L9_CALIB_DATA_SIZE];
    ret = vl53l9_get_calib_data(p_dev, calib_data);
    if (ret) {
        vl53l9_app_handle_error();
    }

    vl53l9_utils_set_profile(p_dev, p_profile);

    /* initialize processing pipeline */
    ret = transform_initialize(p_transform);
    if (ret) {
        vl53l9_app_handle_error();
    }

    /* inspect available streams, capabilities and controls */
    const streams_t *stream_list;
    transform_get_streams(p_transform, &stream_list);
    streams_inspect(stream_list, printf);

    const controls_t *control_list;
    transform_get_controls(p_transform, &control_list);
    controls_inspect(control_list, printf);

    /**
     * NOTE:
     * setting capabilities is a mandatory step:
     *  - at least one input and one output stream must be set
     *  - input stream must be configured before output ones
     *  - there are no default capabilities, they must be explicitly set
     */

    /* build and set stream capabilities */
    const char *raw_pixel_format = (p_profile->dss == VL53L9_DSS_DISABLE) ? "3DMX" : "3DMD";
    capabilities_t *raw_caps = vl53l9_app_create_capabilities(in_width, in_height, raw_pixel_format);
    ret = transform_set_stream_capabilities(p_transform, "raw", raw_caps);
    if (ret) {
        vl53l9_app_handle_error();
    }
    vl53l9_app_free_capabilities(raw_caps);

    capabilities_t *depth_caps = vl53l9_app_create_capabilities(out_width, out_height, "ZF32");
    ret = transform_set_stream_capabilities(p_transform, "depth", depth_caps);
    if (ret) {
        vl53l9_app_handle_error();
    }
    vl53l9_app_free_capabilities(depth_caps);

#if CONF_REFLECTANCE
    capabilities_t *refl_caps = vl53l9_app_create_capabilities(out_width, out_height, "RF32");
    ret = transform_set_stream_capabilities(p_transform, "reflectance", refl_caps);
    if (ret) {
        vl53l9_app_handle_error();
    }
    vl53l9_app_free_capabilities(refl_caps);
#endif /* CONF_REFLECTANCE */

    /* set controls */

    /* NOTE: the following control is mandatory and must be set before calling prepare() */
    ret = transform_set_control(p_transform, "calib-buffer", (value_t){ .val.v_ptr = calib_data, .tid = VTID_POINTER });
    if (ret) {
        vl53l9_app_handle_error();
    }

    /* check pipeline configuration and compute internal parameters required for processing */
    ret = transform_prepare(p_transform);
    if (ret) {
        vl53l9_app_handle_error();
    }

    /* allocate buffer, raw input buffer is double buffered */
    uint8_t capture_index = 0;
    uint8_t process_index = 1;

    buffer_t in_raw_buffer[2] = { vl53l9_app_create_buffer(raw_buffer_size),
                                  vl53l9_app_create_buffer(raw_buffer_size) };

    /* build stream buffers */
    stream_buffer_t stream_items[] = {
        {
            .name = "raw",
            .buffer = in_raw_buffer[capture_index],
        },
        {
            .name = "depth",
            .buffer = vl53l9_app_create_buffer(frame_buffer_size),
        },
#if CONF_REFLECTANCE
        {
            .name = "reflectance",
            .buffer = vl53l9_app_create_buffer(frame_buffer_size),
        },
#endif /* CONF_REFLECTANCE */
    };

    stream_buffers_t stream_buffers = { .items = stream_items,
                                        .size = sizeof(stream_items) / sizeof(stream_buffer_t),
                                        .capacity = sizeof(stream_items) / sizeof(stream_buffer_t),
                                        .item_size = sizeof(stream_buffer_t) };

    ret = vl53l9_set_sync_mode(p_dev, VL53L9_SYNC_MANUAL);
    if (ret) {
        vl53l9_app_handle_error();
    }

    /* acknowledge to avoid stale interrupt event that may occur after reset */
    platform_acknowledge_event(CONF_DEVICE_ID, PLATFORM_GPIO_IT_EVT);

    ret = vl53l9_start(p_dev);
    if (ret) {
        vl53l9_app_handle_error();
    }

    platform_profiler_enable();
    uint32_t start_time = platform_profiler_get_timestamp();
    uint32_t stop_time;
    float frame_rate;

    bool is_first_frame = true;

#if CONF_DISPLAY_FRAME
    /* configure display */
    platform_display_layer_config_t layer_config = { .x_size = out_width,
                                                     .y_size = out_height,
                                                     .x_margin = CONF_LAYER_X_MARGIN,
                                                     .y_margin = CONF_LAYER_Y_MARGIN,
                                                     .scaler = CONF_LAYER_SCALER * p_profile->binning,
                                                     .alpha = CONF_LAYER_ALPHA,
                                                     .frame_buffer = (uint32_t *)g_lcd_layer_depth };

    platform_display_enable();
    platform_display_configure_layer(&layer_config, LTDC_LAYER_1);
    platform_display_set_color_lut(LTDC_LAYER_1);

#if CONF_REFLECTANCE
    platform_display_layer_config_t refl_layer = layer_config;
    refl_layer.alpha = CONF_LAYER_ALPHA / 2;
    refl_layer.frame_buffer = (uint32_t *)g_lcd_layer_refl;
    ret = platform_display_configure_layer(&refl_layer, LTDC_LAYER_2);
    if (ret) {
        vl53l9_app_handle_error();
    }
#endif /* CONF_REFLECTANCE */
#endif /* CONF_DISPLAY_FRAME */

    while (1) {

        /* get pointer to the raw data buffer for the current capture index */
        uint8_t *p_raw_data = buffer_get_data(&in_raw_buffer[capture_index], 0);

        ret = vl53l9_trigger_frame(p_dev);
        if (ret) {
            vl53l9_app_handle_error();
        }

        ret = platform_wait_for_event(CONF_DEVICE_ID, PLATFORM_GPIO_IT_EVT, 1000);
        if (ret) {
            vl53l9_app_handle_error();
        }

        platform_acknowledge_event(CONF_DEVICE_ID, PLATFORM_GPIO_IT_EVT);

        /* grab raw data from sensor and fill input buffer */
        ret = vl53l9_get_frame_async(p_dev, p_raw_data, raw_buffer_size);
        if (ret) {
            vl53l9_app_handle_error();
        }

        /* process the previous frame while the sensor is acquiring the next one */
        if (!is_first_frame) {
            /* make stream buffer point to ready-to-process data while next frame is being acquired in capture buffer */
            stream_buffer_t *raw_stream = stream_buffers_find(&stream_buffers, "raw");
            raw_stream->buffer = in_raw_buffer[process_index];

            ret = transform_process_stream(p_transform, &stream_buffers);
            if (ret) {
                vl53l9_app_handle_error();
            }
        }

        ret = platform_wait_for_event(CONF_DEVICE_ID, PLATFORM_I3C_DMA_RX_EVT, 1000);
        if (ret) {
            vl53l9_app_handle_error();
        }
        platform_acknowledge_event(CONF_DEVICE_ID, PLATFORM_I3C_DMA_RX_EVT);

#if defined(STM32N657xx)
        /* invalidate cache to ensure data coherency with the DMA transfer */
        SCB_InvalidateDCache_by_Addr((uint32_t *)p_raw_data, raw_buffer_size);
#endif

        ret = vl53l9_get_frame_async_ack(p_dev, p_raw_data, raw_buffer_size);
        if (ret) {
            vl53l9_app_handle_error();
        }

        vl53l9_frame_t frame = { 0 };
        ret = vl53l9_utils_parse_frame(p_raw_data, raw_buffer_size, &frame);
        if (ret) {
            vl53l9_app_handle_error();
        }

        /* measure frame rate */
        stop_time = platform_profiler_get_timestamp();
        frame_rate = (1.0f / (float)(platform_profiler_convert_to_us(stop_time - start_time))) * 1000000;
        start_time = stop_time;

        printf("Frame n. %lu @ %u fps\n", (unsigned long)frame.p_metadata->frame_counter, (unsigned int)frame_rate);

        /* swap capture and process buffers */
        capture_index = 1 - capture_index;
        process_index = 1 - process_index;

        if (is_first_frame) {
            is_first_frame = false;
        } else {
            stream_buffer_t *depth_stream = stream_buffers_find(&stream_buffers, "depth");
            uint8_t *depth_data = buffer_get_data(&depth_stream->buffer, 0);
#if CONF_DISPLAY_FRAME
            vl53l9_app_display_frame(&layer_config, depth_data, APP_DISPLAY_LAYER_DEPTH);
#if CONF_REFLECTANCE
            stream_buffer_t *refl_stream = stream_buffers_find(&stream_buffers, "reflectance");
            uint8_t *refl_data = buffer_get_data(&refl_stream->buffer, 0);
            vl53l9_app_display_frame(&refl_layer, refl_data, APP_DISPLAY_LAYER_REFLECTANCE);
#endif /* CONF_REFLECTANCE */
#elif CONF_PRINT_FRAME
            vl53l9_app_print_frame(depth_data, out_height, out_width);
#else
            (void)depth_stream;
            (void)depth_data;
#endif /* CONF_DISPLAY_FRAME || CONF_PRINT_FRAME */
        }
    }
}
