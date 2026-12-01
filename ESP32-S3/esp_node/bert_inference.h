#pragma once

#include "esp_partition.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// Binary layouts shared with Bert/export_weights.py.
typedef struct __attribute__((packed))
{
    uint32_t magic;
    uint16_t version;
    uint8_t node_id, flags;
    uint16_t hidden_size, num_layers;
    uint8_t layer_start, layer_end, num_heads;
    uint16_t head_dim, ffn_size;
    uint8_t dev_classes, act_classes, amt_classes, weight_dtype;
    uint16_t n_tensors, vocab_size, max_pos;
    uint8_t reserved[35];
} bert_weight_header_t;
#ifdef __cplusplus
static_assert(sizeof(bert_weight_header_t) == 64,
    "Weight header size mismatch");
#else
_Static_assert(sizeof(bert_weight_header_t) == 64,
    "Weight header size mismatch");
#endif

typedef struct __attribute__((packed))
{
    char name[40];
    uint8_t dtype, ndim;
    uint16_t shape[4];
    uint32_t offset, size;
    uint8_t reserved[6];
} bert_tensor_entry_t;
#ifdef __cplusplus
static_assert(sizeof(bert_tensor_entry_t) == 64,
    "Tensor directory entry size mismatch");
#else
_Static_assert(sizeof(bert_tensor_entry_t) == 64,
    "Tensor directory entry size mismatch");
#endif

bool IS_INIT_BERT_INFERENCE(const esp_partition_t *partition,
    bert_weight_header_t *header);

// One dispatch per sentence; input/output stay in caller-owned buffers.
// Node 1 input: uint16 token IDs. Other nodes: token_count x 512 FP16 values.
// Nodes 1-3 output FP16 hidden states. Node 4 outputs 3 uint8 class IDs.
bool IS_RUN_BERT_INFERENCE(uint16_t token_count, const uint8_t *input,
    uint8_t *output, size_t data_bytes);
