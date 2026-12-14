/* ina219.h — minimal INA219 driver (prototypes only; bodies in ina219.c) */
#ifndef INA219_H
#define INA219_H

#include "stm32f4xx_hal.h"
#include <stdint.h>

#define INA219_ADDR_HAL     (0x40 << 1)   /* 7-bit 0x40 -> HAL 8-bit form */

#define INA219_REG_CONFIG   0x00
#define INA219_REG_SHUNT    0x01
#define INA219_REG_BUS      0x02
#define INA219_REG_POWER    0x03
#define INA219_REG_CURRENT  0x04
#define INA219_REG_CALIB    0x05

void     INA219_Init(I2C_HandleTypeDef *hi2c);
uint16_t INA219_ReadReg(I2C_HandleTypeDef *hi2c, uint8_t reg);
void     INA219_WriteReg(I2C_HandleTypeDef *hi2c, uint8_t reg, uint16_t val);
uint16_t INA219_ReadBus_mV(I2C_HandleTypeDef *hi2c);      /* bus voltage, mV  */
int16_t  INA219_ReadCurrent_raw(I2C_HandleTypeDef *hi2c); /* raw, x 0.1 mA    */
uint16_t INA219_ReadPower_mW(I2C_HandleTypeDef *hi2c);    /* power, mW        */

#endif /* INA219_H */
