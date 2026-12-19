#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "esp_partition.h"

typedef struct __attribute__((packed)) {
  uint32_t magic;
  uint16_t version;
  uint8_t node_id;
  uint8_t flags;
  uint16_t hidden_size;
  uint16_t num_layers;
  uint8_t layer_start;
  uint8_t layer_end;
  uint8_t num_heads;
  uint16_t head_dim;
  uint16_t ffn_size;
  uint8_t dev_classes;
  uint8_t act_classes;
  uint8_t amt_classes;
  uint8_t weight_dtype;
  uint16_t n_tensors;
  uint16_t vocab_size;
  uint16_t max_pos;
  uint8_t reserved[35];
} bert_weight_header_t;

#ifdef __cplusplus
static_assert(sizeof(bert_weight_header_t) == 64, "BERT weight header must be 64 bytes");
#else
_Static_assert(sizeof(bert_weight_header_t) == 64, "BERT weight header must be 64 bytes");
#endif

// device: 0=led, 1=motor, 2=fan; action: 0=on, 1=off, 2=change, 3=none.
// For NONE, device and amount are 255. Confidence values are percentages.
typedef struct __attribute__((packed)) {
  uint8_t device;
  uint8_t action;
  uint8_t amount;
  uint8_t decision; // 0=OK, 1=HOLD, 2=NONE
  uint8_t confidence_device;
  uint8_t confidence_action;
  uint8_t confidence_amount;
  uint8_t reserved;
} bert_prediction_t;

#ifdef __cplusplus
static_assert(sizeof(bert_prediction_t) == 8, "BERT prediction must be 8 bytes");
#else
_Static_assert(sizeof(bert_prediction_t) == 8, "BERT prediction must be 8 bytes");
#endif

bool IS_INIT_BERT_INFERENCE(const esp_partition_t *partition, bert_weight_header_t *header_out);
bool IS_RUN_BERT_INFERENCE(uint8_t node_id, uint16_t token_count, const uint8_t *input,
                       uint8_t *output, bert_prediction_t *prediction);
