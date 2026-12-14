#include "ina219.h"

void INA219_WriteReg(I2C_HandleTypeDef *hi2c, uint8_t reg, uint16_t val) {
    uint8_t buf[2] = { (uint8_t)(val >> 8), (uint8_t)(val & 0xFF) };
    HAL_I2C_Mem_Write(hi2c, INA219_ADDR_HAL, reg, I2C_MEMADD_SIZE_8BIT, buf, 2, 100);
}

uint16_t INA219_ReadReg(I2C_HandleTypeDef *hi2c, uint8_t reg) {
    uint8_t buf[2] = { 0, 0 };
    HAL_I2C_Mem_Read(hi2c, INA219_ADDR_HAL, reg, I2C_MEMADD_SIZE_8BIT, buf, 2, 100);
    return ((uint16_t)buf[0] << 8) | buf[1];
}

void INA219_Init(I2C_HandleTypeDef *hi2c) {
    INA219_WriteReg(hi2c, INA219_REG_CONFIG, 0x8000);   /* soft reset       */
    HAL_Delay(2);
    INA219_WriteReg(hi2c, INA219_REG_CALIB, 4096);      /* CAL = 0x1000     */
    INA219_WriteReg(hi2c, INA219_REG_CONFIG, 0x3FFF);   /* 32 V, PGA /8, 128-sample avg, continuous */
}

uint16_t INA219_ReadBus_mV(I2C_HandleTypeDef *hi2c) {
    uint16_t raw = INA219_ReadReg(hi2c, INA219_REG_BUS);
    return (uint16_t)((raw >> 3) * 4);                  /* LSB = 4 mV       */
}

int16_t INA219_ReadCurrent_raw(I2C_HandleTypeDef *hi2c) {
    return (int16_t)INA219_ReadReg(hi2c, INA219_REG_CURRENT);  /* x 0.1 mA  */
}

uint16_t INA219_ReadPower_mW(I2C_HandleTypeDef *hi2c) {
    return (uint16_t)(INA219_ReadReg(hi2c, INA219_REG_POWER) * 2); /* LSB=2mW */
}
