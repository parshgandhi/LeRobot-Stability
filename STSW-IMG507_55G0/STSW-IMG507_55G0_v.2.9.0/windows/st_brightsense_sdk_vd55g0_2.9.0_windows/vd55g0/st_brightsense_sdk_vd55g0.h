#pragma once
#include <stdint.h>
#include <cstddef>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Initializes the board. The sensor is already boot and ready to stream.
 */
void init_board(uint16_t p_i2c_address, int32_t* p_board_id);

/**
 * @brief get board serial
 */
void get_board_serial(char* serial, uint16_t buffer_size, int32_t p_board_id);

/**
 * @brief Get board type.
 */
uint8_t get_board_type(int32_t p_board_id);

/**
 * @brief Set capture board GPIO.
 */
void set_gpio(uint32_t p_gpio_id, uint32_t p_gpio_state, int32_t p_board_id);

/**
 * @brief Set capture board GPIO to Ouput.
 */
void set_gpio_out(uint32_t p_gpio_id, int32_t p_board_id);

/**
 * @brief Set capture board GPIO to Input.
 */
void set_gpio_in(uint32_t p_gpio_id, int32_t p_board_id);

/**
 * @brief Set capture board GPIO to PWM mode.
 */
void set_gpio_pwm(uint32_t p_gpio_id, float p_frequency_hz, float p_pulse_width_s, uint8_t p_pwm_id, int32_t p_board_id);

/**
 * @brief Disable PWM on capture board GPIO.
 */
void set_gpio_pwm_disable(uint32_t p_gpio_id, int32_t p_board_id);

/**
 * @brief Set external clock frequency in Hz.
 */
void set_ext_clk(uint32_t p_ext_freq, int32_t p_board_id);

/**
 * @brief Resets the device to its initial state.
 */
void reset_device(int32_t p_board_id);

/**
 * @brief Reboots the device.
 */
void reboot_device(int32_t p_board_id);

/**
 * @brief Initializes the device with custom communication arguments.
 */
void init_device(const char* p_argv, int32_t p_board_id);

/**
 * @brief Adds one serializer/deserializer endpoint after board initialization.
 */
void add_serdes(uint16_t SerDesI2cAddress, const char* Argv, int32_t p_board_id);

/**
 * @brief Adds one LedDriver endpoint after board initialization.
 */
void add_led_driver(uint16_t LedDriverI2cAddress, const char* protocol, const char* Argv, int32_t p_board_id);

/**
 * @brief Selects which sensor I2C endpoint subsequent device register accesses target.
 */
void select_device(uint16_t p_i2c_address, const char* p_argv, int32_t p_board_id);

typedef struct DetectedI2cDevice {
    uint16_t address;
    const char* protocol;
    uint16_t adapter_id;
} DetectedI2cDevice;

/**
 * @brief Scans available devices with the built-in communication settings.
 *
 * @param[out] p_detected_devices Buffer receiving detected I2C devices and communication settings.
 * @param[in] p_max_devices Maximum number of entries that can be written to p_detected_devices.
 * @param[in] p_start_address Inclusive first 8-bit address to scan.
 * @param[in] p_end_address Inclusive last 8-bit address to scan.
 * @param[in] p_board_id Board identifier returned by init_board.
 * @return Number of devices written to p_detected_devices.
 */
uint32_t scan_i2c_bus(DetectedI2cDevice* p_detected_devices, uint32_t p_max_devices, uint16_t p_start_address, uint16_t p_end_address, int32_t p_board_id);

/**
 * @brief Reconfigure the CSI receiver.
 *
 * @param[out] p_lane_number Lanes used by the device.
 * @param[out] p_data_rate_mbps Data rate used by the device (Mbps).
 * @param[out] p_width Image width.
 * @param[out] p_height Image height (2 lines will be added for status lines).
 * @param[out] p_bit_per_pixel Image pixel bit width.
 * @param[out] p_pixel_clock_hz Device pixel frquency (Hz).
 */
void configureCsiReceiver(uint8_t p_lane_number, uint32_t p_data_rate_mbps, uint32_t p_width, uint32_t p_height, uint32_t p_bit_per_pixel, uint32_t p_pixel_clock_hz, int32_t p_board_id);

/**
 * @brief Starts the streaming of data from the device.
 */
void start_stream(int32_t p_board_id);

/**
 * @brief Retrieves the maximum frame size supported by the device.
 *
 * @param[out] p_max_frame_size Pointer to store the maximum frame size.
 */
void get_max_frame_size(uint32_t* p_max_frame_size, int32_t p_board_id);

/**
 * @brief Retrieves a raw frame from the device.
 *
 * @param[out] p_buffer_pointer Pointer to the buffer where the raw frame will be stored.
 * @param[out] p_frame_size Pointer to store the size of the raw frame.
 */
void get_raw_frame(uint8_t* p_capture_buffer, uint32_t p_capture_buffer_size, int32_t* p_payload_buffer_offset, uint32_t* p_payload_buffer_size, int32_t p_board_id);

/**
 * @brief Stops the streaming of data from the device.
 */
void stop_stream(int32_t p_board_id);

/**
 * @brief Deinitializes the board, releasing any resources.
 */
void deinit_board(int32_t p_board_id);

/**
 * @brief Writes an 8-bit value to a specified register.
 *
 * @param[in] RegIndex The index of the register.
 * @param[in] Val The 8-bit value to write.
 */
void Write8(uint64_t RegIndex, uint8_t Val, int32_t p_board_id);

/**
 * @brief Writes a 16-bit value to a specified register.
 *
 * @param[in] RegIndex The index of the register.
 * @param[in] Val The 16-bit value to write.
 */
void Write16(uint64_t RegIndex, uint16_t Val, int32_t p_board_id);

/**
 * @brief Writes a 32-bit value to a specified register.
 *
 * @param[in] RegIndex The index of the register.
 * @param[in] Val The 32-bit value to write.
 */
void Write32(uint64_t RegIndex, uint32_t Val, int32_t p_board_id);

/**
 * @brief Reads an 8-bit value from a specified register.
 *
 * @param[in] RegIndex The index of the register.
 * @param[out] pVal Pointer to store the 8-bit value read.
 */
void Read8(uint64_t RegIndex, uint8_t* pVal, int32_t p_board_id);

/**
 * @brief Writes an 8-bit value to a serializer/deserializer register.
 */
void WriteSerDes8(uint16_t SerDesI2cAddress, uint64_t RegIndex, uint8_t Val, int32_t p_board_id);

/**
 * @brief Reads an 8-bit value from a serializer/deserializer register.
 */
void ReadSerDes8(uint16_t SerDesI2cAddress, uint64_t RegIndex, uint8_t* pVal, int32_t p_board_id);

/**
 * @brief Waits until a serializer/deserializer 8-bit register reaches a value.
 */
void WaitSerDes8(uint16_t SerDesI2cAddress, uint64_t RegIndex, uint8_t ValueExpected, int64_t TimeOutInMs, int32_t PullingInMs, int32_t p_board_id);

/**
 * @brief Writes an 8-bit value to a LedDriver register.
 */
void WriteLedDriver8(uint16_t LedDriverI2cAddress, uint64_t RegIndex, uint8_t Val, int32_t p_board_id);

/**
 * @brief Reads an 8-bit value from a LedDriver register.
 */
void ReadLedDriver8(uint16_t LedDriverI2cAddress, uint64_t RegIndex, uint8_t* pVal, int32_t p_board_id);

/**
 * @brief Reads a 16-bit value from a specified register.
 *
 * @param[in] RegIndex The index of the register.
 * @param[out] pVal Pointer to store the 16-bit value read.
 */
void Read16(uint64_t RegIndex, uint16_t* pVal, int32_t p_board_id);

/**
 * @brief Reads a 32-bit value from a specified register.
 *
 * @param[in] RegIndex The index of the register.
 * @param[out] pVal Pointer to store the 32-bit value read.
 */
void Read32(uint64_t RegIndex, uint32_t* pVal, int32_t p_board_id);

/** @brief
*	Wait until a register reaches a specific 8 bits value.
*	This is done thru polling.
*	@param[in] RegIndex Index of the register.
*	@param[in] ValueExpected Expected value.
*	@param[in] TimeOutInMs Timeout in millisecond.
*	@param[in] PullingInMs Waiting time between reads.
*	@return false on success else call GetError().
*/
void Wait8(uint64_t RegIndex, uint8_t ValueExpected, int64_t TimeOutInMs, int32_t PullingInMs, int32_t p_board_id);

/** @brief
*	Wait until a register reaches a specific 16 bits value.
*	This is done thru polling.
*	@param[in] RegIndex Index of the register.
*	@param[in] ValueExpected Expected value.
*	@param[in] TimeOutInMs Timeout in millisecond.
*	@param[in] PullingInMs Waiting time between reads.
*	@return false on success else call GetError().
*/
void Wait16(uint64_t RegIndex, uint16_t ValueExpected, int64_t  TimeOutInMs, int32_t PullingInMs, int32_t p_board_id);

/** @brief
*	Wait until a register reaches a specific 32 bits value.
*	This is done thru polling.
*	@param[in] RegIndex Index of the register.
*	@param[in] ValueExpected Expected value.
*	@param[in] TimeOutInMs Timeout in millisecond.
*	@param[in] PullingInMs Waiting time between reads.
*	@return false on success else call GetError().
*/
void Wait32(uint64_t RegIndex, uint32_t ValueExpected, int64_t TimeOutInMs, int32_t PullingInMs, int32_t p_board_id);

/** @brief
*	Read a burst data's thru the comms interface
*	@param[in] RegIndex Starting address register.
*	@param[out] pData Pointer of the first element of the read value table
*	@param[in] SizeOfDatas Number of bytes to read
*	@param[in] BurstSize The size of the burst in bytes
*/
void WriteBurst(uint64_t RegIndex, uint8_t* pData, uint64_t SizeOfDatas, uint32_t BurstSize, int32_t p_board_id);

/** @brief
*	Read a burst data's thru the comms interface
*	@param[in] RegIndex Starting address register
*	@param[out] pData Pointer of the first element of the read value table
*	@param[in] SizeOfDatas Number of bytes to read
*	@param[in] BurstSize The size of the burst in bytes
*/
void ReadBurst(uint64_t RegIndex, uint8_t* pData, uint64_t SizeOfDatas, uint32_t BurstSize, int32_t p_board_id);

/** \brief Fast unpacking of RAW10 data (flat buffer to flat buffer)
    */
void decodeRaw10(const uint8_t* raw10_data, size_t n_bytes, uint16_t* out_pixels);

/** \brief Fast unpacking of RAW12 data (flat buffer to flat buffer)
    */
void decodeRaw12(const uint8_t* raw12_data, size_t n_bytes, uint16_t* out_pixels);

/**
 * @brief Executes a script from the specified absolute path.
 *
 * @param[in] pAbsolutePathOfScriptFile The absolute path of the script file to execute.
 */
void ExecuteScript(const char* pAbsolutePathOfScriptFile, int32_t p_board_id);

/** @brief
*	Load a binary file thru the comms interface.
*	@param[in] pAbsolutePathOfBinaryFile Absolute path of the binary file.
*	@param[in] RegIndex  Starting base address to write the binary file.
*	@param[in] BurstSize The size of the burst in bytes.
*	@return false on success else call GetError().
*/
int load_binary(const char* pAbsolutePathOfBinaryFile, uint64_t RegIndex, uint32_t BurstSize, int32_t p_board_id);

#ifdef __cplusplus
}
#endif