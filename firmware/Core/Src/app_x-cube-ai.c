
/**
  ******************************************************************************
  * @file    app_x-cube-ai.c
  * @author  X-CUBE-AI C code generator
  * @brief   AI program body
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

 /*
  * Description
  *   v1.0 - Minimum template to show how to use the Embedded Client API
  *          model. Only one input and one output is supported. All
  *          memory resources are allocated statically (AI_NETWORK_XX, defines
  *          are used).
  *          Re-target of the printf function is out-of-scope.
  *   v2.0 - add multiple IO and/or multiple heap support
  *
  *   For more information, see the embeded documentation:
  *
  *       [1] %X_CUBE_AI_DIR%/Documentation/index.html
  *
  *   X_CUBE_AI_DIR indicates the location where the X-CUBE-AI pack is installed
  *   typical : C:\Users\[user_name]\STM32Cube\Repository\STMicroelectronics\X-CUBE-AI\7.1.0
  */

#ifdef __cplusplus
 extern "C" {
#endif

/* Includes ------------------------------------------------------------------*/

#if defined ( __ICCARM__ )
#elif defined ( __CC_ARM ) || ( __GNUC__ )
#endif

/* System headers */
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <inttypes.h>
#include <string.h>

#include "app_x-cube-ai.h"
#include "main.h"
#include "ai_datatypes_defines.h"
#include "network.h"
#include "network_data.h"

/* USER CODE BEGIN includes */
#include "test_data.h"
#include "ina219.h"
#include "i2c.h"
/* USER CODE END includes */

/* IO buffers ----------------------------------------------------------------*/

#if !defined(AI_NETWORK_INPUTS_IN_ACTIVATIONS)
AI_ALIGNED(4) ai_i8 data_in_1[AI_NETWORK_IN_1_SIZE_BYTES];
ai_i8* data_ins[AI_NETWORK_IN_NUM] = {
data_in_1
};
#else
ai_i8* data_ins[AI_NETWORK_IN_NUM] = {
NULL
};
#endif

#if !defined(AI_NETWORK_OUTPUTS_IN_ACTIVATIONS)
AI_ALIGNED(4) ai_i8 data_out_1[AI_NETWORK_OUT_1_SIZE_BYTES];
ai_i8* data_outs[AI_NETWORK_OUT_NUM] = {
data_out_1
};
#else
ai_i8* data_outs[AI_NETWORK_OUT_NUM] = {
NULL
};
#endif

/* Activations buffers -------------------------------------------------------*/

AI_ALIGNED(32)
static uint8_t pool0[AI_NETWORK_DATA_ACTIVATION_1_SIZE];

ai_handle data_activations0[] = {pool0};

/* AI objects ----------------------------------------------------------------*/

static ai_handle network = AI_HANDLE_NULL;

static ai_buffer* ai_input;
static ai_buffer* ai_output;

static void ai_log_err(const ai_error err, const char *fct)
{
  /* USER CODE BEGIN log */
  if (fct)
    printf("TEMPLATE - Error (%s) - type=0x%02x code=0x%02x\r\n", fct,
        err.type, err.code);
  else
    printf("TEMPLATE - Error - type=0x%02x code=0x%02x\r\n", err.type, err.code);

  do {} while (1);
  /* USER CODE END log */
}

static int ai_boostrap(ai_handle *act_addr)
{
  ai_error err;

  /* Create and initialize an instance of the model */
  err = ai_network_create_and_init(&network, act_addr, NULL);
  if (err.type != AI_ERROR_NONE) {
    ai_log_err(err, "ai_network_create_and_init");
    return -1;
  }

  ai_input = ai_network_inputs_get(network, NULL);
  ai_output = ai_network_outputs_get(network, NULL);

#if defined(AI_NETWORK_INPUTS_IN_ACTIVATIONS)
  /*  In the case where "--allocate-inputs" option is used, memory buffer can be
   *  used from the activations buffer. This is not mandatory.
   */
  for (int idx=0; idx < AI_NETWORK_IN_NUM; idx++) {
	data_ins[idx] = ai_input[idx].data;
  }
#else
  for (int idx=0; idx < AI_NETWORK_IN_NUM; idx++) {
	  ai_input[idx].data = data_ins[idx];
  }
#endif

#if defined(AI_NETWORK_OUTPUTS_IN_ACTIVATIONS)
  /*  In the case where "--allocate-outputs" option is used, memory buffer can be
   *  used from the activations buffer. This is no mandatory.
   */
  for (int idx=0; idx < AI_NETWORK_OUT_NUM; idx++) {
	data_outs[idx] = ai_output[idx].data;
  }
#else
  for (int idx=0; idx < AI_NETWORK_OUT_NUM; idx++) {
	ai_output[idx].data = data_outs[idx];
  }
#endif

  return 0;
}

static int ai_run(void)
{
  ai_i32 batch;

  batch = ai_network_run(network, ai_input, ai_output);
  if (batch != 1) {
    ai_log_err(ai_network_get_error(network),
        "ai_network_run");
    return -1;
  }

  return 0;
}

/* USER CODE BEGIN 2 */

/* --- Week 8: active-inference power + latency, runs once before validation --- */
static void measure_active_power(void)
{
    /* Enable the DWT cycle counter (free-running, core-clock resolution) */
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CYCCNT = 0;
    DWT->CTRL  |= DWT_CTRL_CYCCNTENA_Msk;

    /* Load one real window so we time/measure a representative inference */
    memcpy(data_ins[0], TEST_WINDOWS[0], WINDOW_SIZE);

    /* Warm up */
    for (int i = 0; i < 5; i++) ai_run();

    /* Latency: average core cycles over L inferences */
    const int L = 50;
    uint32_t c0 = DWT->CYCCNT;
    for (int i = 0; i < L; i++) ai_run();
    uint32_t c1 = DWT->CYCCNT;
    uint32_t cyc_per = (c1 - c0) / L;
    uint32_t mhz     = SystemCoreClock / 1000000u;
    uint32_t us_int  = cyc_per / mhz;
    uint32_t us_frac = ((cyc_per % mhz) * 1000u) / mhz;   /* 3 decimals */

    /* Active power: run inference flat-out ~500 ms while INA219 averages */
    uint32_t infers = 0;
    uint32_t t0 = HAL_GetTick();
    while ((HAL_GetTick() - t0) < 500u) { ai_run(); infers++; }

    int mV  = INA219_ReadBus_mV(&hi2c1);
    int cur = INA219_ReadCurrent_raw(&hi2c1);
    int mW  = INA219_ReadPower_mW(&hi2c1);

    printf("\r\n--- ACTIVE power (continuous inference) ---\r\n");
    printf("ACTIVE: Vbus=%d mV  I=%d.%d mA  P=%d mW\r\n",
           mV, cur/10, (cur<0?-cur:cur)%10, mW);
    printf("Latency: %lu cycles/inf = %lu.%03lu us  (@ %lu MHz)\r\n",
           (unsigned long)cyc_per, (unsigned long)us_int,
           (unsigned long)us_frac, (unsigned long)mhz);
    printf("Throughput: %lu inferences in 500 ms\r\n", (unsigned long)infers);
}

/* Step 4 test-harness state — persists across function calls */
static int g_window_idx     = 0;
static int g_match_count    = 0;
static int g_mismatch_count = 0;
static int g_tp = 0;   /* fault correctly flagged ANOMALY */
static int g_tn = 0;   /* normal correctly flagged NORMAL */
static int g_fp = 0;   /* normal wrongly flagged ANOMALY */
static int g_fn = 0;   /* fault wrongly flagged NORMAL  */

/**
 * Feed the next pre-quantized test window into the model's input buffer.
 * Returns 0 to continue, -1 to terminate the inference loop.
 */
int acquire_and_process_data(ai_i8* data[])
{
  if (g_window_idx >= N_WINDOWS) {
    /* All windows processed — print summary and terminate the loop */
    printf("\r\nDONE - %d/%d windows: %d matches, %d mismatches\r\n",
           N_WINDOWS, N_WINDOWS, g_match_count, g_mismatch_count);
    printf("Confusion: TP=%d TN=%d FP=%d FN=%d   accuracy=%d/%d\r\n",
           g_tp, g_tn, g_fp, g_fn,
           g_tp + g_tn, N_WINDOWS);
    return -1;
  }

  /* Copy pre-quantized int8 window directly into the model input buffer.
   * The host script (export_test_data.py) already did the float->int8 quant,
   * so this avoids any host-vs-MCU floating-point math differences. */
  memcpy(data[0], TEST_WINDOWS[g_window_idx], WINDOW_SIZE);

  /* Throttle so PuTTY can keep up and the output is readable */
  HAL_Delay(100);
  return 0;
}

/**
 * Read the model's int8 output, dequantize to a printable score,
 * compare against the desktop reference, and report.
 */
int post_process(ai_i8* data[])
{
    /* Read raw int8 sigmoid output */
    int8_t raw = (int8_t)data[0][0];

    /* Integer-math dequantization to 4 decimal places */
    int q          = (int)raw - (int)OUTPUT_ZP;            /* 0..255 */
    int score_int  = q / 256;                              /* always 0 for sigmoid */
    int score_frac = ((q * 100000) / 256 + 5) / 10;        /* 4-decimal, half-up */

    /* Desktop reference match */
    int  desktop   = (int)DESKTOP_INT8_SCORES[g_window_idx];
    const char *match_str = (raw == (int8_t)desktop) ? "MATCH" : "MISMATCH";
    if (raw == (int8_t)desktop) g_match_count++;
    else                        g_mismatch_count++;

    /* Anomaly decision */
    int is_anomaly = (raw >= ANOMALY_THRESHOLD_INT8);
    int is_fault   = (TEST_LABELS[g_window_idx] != 0);
    const char *decision_str = is_anomaly ? "ANOMALY" : "NORMAL ";

    if      ( is_anomaly &&  is_fault) g_tp++;
    else if (!is_anomaly && !is_fault) g_tn++;
    else if ( is_anomaly && !is_fault) g_fp++;
    else                               g_fn++;

    printf("[%2d/%d] %-10s raw=%4d  score=%d.%04d  decision=%s  desktop=%4d  %s\r\n",
           g_window_idx + 1, N_WINDOWS,
           TEST_LABEL_STRINGS[g_window_idx],
           (int)raw, score_int, score_frac,
           decision_str, desktop, match_str);

    g_window_idx++;
    return 0;
}

/* USER CODE END 2 */

/* Entry points --------------------------------------------------------------*/

void MX_X_CUBE_AI_Init(void)
{
    /* USER CODE BEGIN 5 */
  printf("\r\nTEMPLATE - initialization\r\n");

  ai_boostrap(data_activations0);
    /* USER CODE END 5 */
}

void MX_X_CUBE_AI_Process(void)
{
    /* USER CODE BEGIN 6 */
  int res = -1;

  measure_active_power();   /* Week 8: power + latency, once before validation */

  printf("TEMPLATE - run - main loop\r\n");

  if (network) {

    do {
      /* 1 - acquire and pre-process input data */
      res = acquire_and_process_data(data_ins);
      /* 2 - process the data - call inference engine */
      if (res == 0)
        res = ai_run();
      /* 3- post-process the predictions */
      if (res == 0)
        res = post_process(data_outs);
    } while (res==0);
  }

  /* The loop exits only when acquire_and_process_data() returns -1 after the
   * final window — a clean, intentional end of the validation run, NOT an error.
   * A genuine ai_run() failure calls ai_log_err() and halts inside ai_run(), so
   * control never reaches here in the error case. Report success and halt so
   * main()'s while(1) doesn't restart the whole run. */
  printf("Validation complete - halting.\r\n");
  while (1) { }
    /* USER CODE END 6 */
}
#ifdef __cplusplus
}
#endif
