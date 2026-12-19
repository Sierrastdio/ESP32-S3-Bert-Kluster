#include "bert_inference.h"

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_partition.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

namespace
{
constexpr uint32_t kMagic = 0x42455254u;
constexpr uint16_t kVersion = 1;
constexpr int kHidden = 512;
constexpr int kHeads = 8;
constexpr int kHeadDim = 64;
constexpr int kFfn = 2048;
constexpr int kMaxTokens = 64;
constexpr float kLayerNormEpsilon = 1e-12f;
constexpr float kConfidenceThreshold = 0.60f;
constexpr uint8_t kDtypeFp32 = 0;
constexpr uint8_t kDtypeFp16 = 1;
const char *kTag = "BERT_INFER";

typedef struct __attribute__((packed))
{
  char name[40];
  uint8_t dtype;
  uint8_t ndim;
  uint16_t shape[4];
  uint32_t offset;
  uint32_t size;
  uint8_t padding[6];
} tensor_entry_t;
static_assert(sizeof(tensor_entry_t) == 64, "Tensor directory entry must be 64 bytes");

struct Tensor
{
  char name[40] = {};
  const uint8_t *data = nullptr;
  uint8_t dtype = 0;
  uint8_t ndim = 0;
  uint16_t shape[4] = {};
  uint32_t size = 0;
};

struct Workspace
{
  float *hidden_a = nullptr;
  float *hidden_b = nullptr;
  float *query = nullptr;
  float *key = nullptr;
  float *value = nullptr;
  float *context = nullptr;
  float *attention = nullptr;
  float *residual = nullptr;
  float *ffn = nullptr;
} g_work;

const uint8_t *g_mapping = nullptr;
esp_partition_mmap_handle_t g_mapping_handle = 0;
size_t g_mapping_size = 0;
bert_weight_header_t g_header = {};
Tensor g_tensors[160];
size_t g_tensor_count = 0;

void free_workspace()
{
  float **items[] = {&g_work.hidden_a, &g_work.hidden_b, &g_work.query, &g_work.key, &g_work.value, &g_work.context, &g_work.attention,
    &g_work.residual, &g_work.ffn};
  for (float **p : items)
  {
    if (*p)
      heap_caps_free(*p);
    *p = nullptr;
  }
}

bool allocate_workspace()
{
  free_workspace();
  const size_t h = (size_t)kMaxTokens * kHidden * sizeof(float);
  const size_t f = (size_t)kMaxTokens * kFfn * sizeof(float);
  float **items[] = {&g_work.hidden_a, &g_work.hidden_b, &g_work.query, &g_work.key, &g_work.value, &g_work.context, &g_work.attention,
    &g_work.residual};
  for (float **p : items)
  {
    *p = (float *)heap_caps_malloc(h, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!*p)
    {
      free_workspace();
      ESP_LOGE(kTag, "PSRAM workspace allocation failed (%u bytes)", (unsigned)h);
      return false;
    }
  }
  g_work.ffn = (float *)heap_caps_malloc(f, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!g_work.ffn)
  {
    free_workspace();
    ESP_LOGE(kTag, "PSRAM FFN allocation failed (%u bytes)", (unsigned)f);
    return false;
  }
  return true;
}

float FP16_TO_FLOAT(const uint8_t *p)
{
  uint16_t h;
  memcpy(&h, p, sizeof(h));
  const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mantissa = h & 0x03ffu;
  uint32_t bits;
  if (exp == 0)
  {
    if (mantissa == 0)
    {
      bits = sign;
    }
    else
    {
      int shift = 0;
      while ((mantissa & 0x0400u) == 0)
      {
        mantissa <<= 1;
        ++shift;
      }
      mantissa &= 0x03ffu;
      bits = sign | ((uint32_t)(127 - 14 - shift) << 23) | (mantissa << 13);
    }
  }
  else if (exp == 31)
  {
    bits = sign | 0x7f800000u | (mantissa << 13);
  }
  else
  {
    bits = sign | ((exp + (127 - 15)) << 23) | (mantissa << 13);
  }
  float value;
  memcpy(&value, &bits, sizeof(value));
  return value;
}

void FLOAT_TO_FP16(uint8_t *p, float value)
{
  uint32_t bits;
  memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  int exp = (int)((bits >> 23) & 0xffu) - 127 + 15;
  uint32_t mantissa = bits & 0x7fffffu;
  uint16_t out;
  if (((bits >> 23) & 0xffu) == 0xffu)
  {
    out = (uint16_t)(sign | 0x7c00u | (mantissa ? 0x0200u : 0));
  }
  else if (exp <= 0)
  {
    if (exp < -10)
      out = (uint16_t)sign;
    else
    {
      mantissa = (mantissa | 0x800000u) >> (1 - exp);
      out = (uint16_t)(sign | ((mantissa + 0x1000u) >> 13));
    }
  }
  else if (exp >= 31)
  {
    out = (uint16_t)(sign | 0x7c00u);
  }
  else
  {
    out = (uint16_t)(sign | ((uint32_t)exp << 10) | ((mantissa + 0x1000u) >> 13));
  }
  memcpy(p, &out, sizeof(out));
}

Tensor *IS_FIND_TENSOR(const char *name)
{
  for (size_t i = 0; i < g_tensor_count; ++i)
    if (strncmp(g_tensors[i].name, name, sizeof(g_tensors[i].name)) == 0)
      return &g_tensors[i];
  return nullptr;
}

float GET_WEIGHT_VALUE(const Tensor *t, size_t index)
{ return t->dtype == kDtypeFp16 ? FP16_TO_FLOAT(t->data + index * 2) : ((const float *)(const void *)t->data)[index]; }

bool tensor_shape(Tensor *t, const char *name, int ndim, int d0, int d1 = 0)
{
  (void)name;
  if (!t || t->ndim != ndim || t->shape[0] != d0 || (ndim > 1 && t->shape[1] != d1))
  {
    ESP_LOGE(kTag, "Missing or invalid tensor %s", name);
    return false;
  }
  return true;
}

bool IS_APPLY_DENSE_TOKENS(const float *x, float *y, int rows, int in_features, int out_features, Tensor *weight, Tensor *bias)
{
  if (!tensor_shape(weight, "IS_APPLY_DENSE_TOKENS weight", 2, out_features, in_features) || !tensor_shape(bias, "IS_APPLY_DENSE_TOKENS bias", 1, out_features))
    return false;
  for (int r = 0; r < rows; ++r)
  {
    const float *xr = x + (size_t)r * in_features;
    float *yr = y + (size_t)r * out_features;
    for (int o = 0; o < out_features; ++o)
    {
      float sum = GET_WEIGHT_VALUE(bias, o);
      const size_t row = (size_t)o * in_features;
      for (int i = 0; i < in_features; ++i)
        sum += GET_WEIGHT_VALUE(weight, row + i) * xr[i];
      yr[o] = sum;
    }
    if ((r & 3) == 3)
      vTaskDelay(1);
  }
  return true;
}

bool IS_APPLY_LAYER_NORM_RESIDUAL(const float *x, const float *residual, float *y, int rows, Tensor *weight, Tensor *bias)
{
  if (!tensor_shape(weight, "LayerNorm weight", 1, kHidden) || !tensor_shape(bias, "LayerNorm bias", 1, kHidden))
    return false;
  for (int r = 0; r < rows; ++r)
  {
    const float *xr = x + (size_t)r * kHidden;
    const float *rr = residual ? residual + (size_t)r * kHidden : nullptr;
    float mean = 0.0f;
    for (int i = 0; i < kHidden; ++i)
      mean += xr[i] + (rr ? rr[i] : 0.0f);
    mean /= kHidden;
    float variance = 0.0f;
    for (int i = 0; i < kHidden; ++i)
    {
      const float d = xr[i] + (rr ? rr[i] : 0.0f) - mean;
      variance += d * d;
    }
    const float scale = 1.0f / sqrtf(variance / kHidden + kLayerNormEpsilon);
    float *yr = y + (size_t)r * kHidden;
    for (int i = 0; i < kHidden; ++i)
      yr[i] = ((xr[i] + (rr ? rr[i] : 0.0f) - mean) * scale) * GET_WEIGHT_VALUE(weight, i) + GET_WEIGHT_VALUE(bias, i);
  }
  return true;
}

bool IS_APPLY_TRANSFORMER_LAYER(int layer, const float *input, float *output, int tokens)
{
  char name[48];
  auto get = [&](const char *suffix) -> Tensor * {
    snprintf(name, sizeof(name), "l%d.%s", layer, suffix);
    return IS_FIND_TENSOR(name);
  };
  if (!IS_APPLY_DENSE_TOKENS(input, g_work.query, tokens, kHidden, kHidden, get("attn.q.w"), get("attn.q.b")) ||
      !IS_APPLY_DENSE_TOKENS(input, g_work.key, tokens, kHidden, kHidden, get("attn.k.w"), get("attn.k.b")) ||
      !IS_APPLY_DENSE_TOKENS(input, g_work.value, tokens, kHidden, kHidden, get("attn.v.w"), get("attn.v.b")))
    return false;

  for (int head = 0; head < kHeads; ++head)
  {
    const int offset = head * kHeadDim;
    for (int q = 0; q < tokens; ++q)
    {
      float scores[kMaxTokens];
      float max_score = -INFINITY;
      const float *qv = g_work.query + (size_t)q * kHidden + offset;
      for (int k = 0; k < tokens; ++k)
      {
        const float *kv = g_work.key + (size_t)k * kHidden + offset;
        float dot = 0.0f;
        for (int d = 0; d < kHeadDim; ++d)
          dot += qv[d] * kv[d];
        scores[k] = dot * (1.0f / 8.0f); // 1/sqrt(64)
        if (scores[k] > max_score)
          max_score = scores[k];
      }
      float denom = 0.0f;
      for (int k = 0; k < tokens; ++k)
      {
        scores[k] = expf(scores[k] - max_score);
        denom += scores[k];
      }
      const float inv = 1.0f / denom;
      float *ctx = g_work.context + (size_t)q * kHidden + offset;
      for (int d = 0; d < kHeadDim; ++d)
      {
        float sum = 0.0f;
        for (int k = 0; k < tokens; ++k)
          sum += scores[k] * inv * g_work.value[(size_t)k * kHidden + offset + d];
        ctx[d] = sum;
      }
    }
  }

  if (!IS_APPLY_DENSE_TOKENS(g_work.context, g_work.attention, tokens, kHidden, kHidden, get("attn.o.w"), get("attn.o.b")) ||
      !IS_APPLY_LAYER_NORM_RESIDUAL(g_work.attention, input, g_work.residual, tokens, get("attn.ln.w"), get("attn.ln.b")) ||
      !IS_APPLY_DENSE_TOKENS(g_work.residual, g_work.ffn, tokens, kHidden, kFfn, get("ffn.w1"), get("ffn.b1")))
    return false;

  const size_t fcount = (size_t)tokens * kFfn;
  for (size_t i = 0; i < fcount; ++i)
  {
    const float x = g_work.ffn[i];
    g_work.ffn[i] = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
  }
  if (!IS_APPLY_DENSE_TOKENS(g_work.ffn, g_work.attention, tokens, kFfn, kHidden, get("ffn.w2"), get("ffn.b2")) ||
      !IS_APPLY_LAYER_NORM_RESIDUAL(g_work.attention, g_work.residual, output, tokens, get("ffn.ln.w"), get("ffn.ln.b")))
    return false;
  return true;
}

float *run_layers(uint8_t first, uint8_t last, int tokens)
{
  float *current = g_work.hidden_a;
  float *next = g_work.hidden_b;
  for (uint8_t li = first; li <= last; ++li)
  {
    if (!IS_APPLY_TRANSFORMER_LAYER(li, current, next, tokens))
      return nullptr;
    float *tmp = current;
    current = next;
    next = tmp;
    ESP_LOGI(kTag, "Layer %u complete", li);
  }
  return current;
}

void softmax_confidence(const float *logits, int count, int *best, uint8_t *confidence)
{
  float maxv = logits[0];
  *best = 0;
  for (int i = 1; i < count; ++i)
    if (logits[i] > maxv)
    {
      maxv = logits[i];
      *best = i;
    }
  float sum = 0.0f;
  for (int i = 0; i < count; ++i)
    sum += expf(logits[i] - maxv);
  float p = 1.0f / sum;
  for (int i = 0; i < count; ++i)
  {
    const float pi = expf(logits[i] - maxv) / sum;
    if (pi > p)
      p = pi;
  }
  *confidence = (uint8_t)fminf(100.0f, fmaxf(0.0f, roundf(p * 100.0f)));
}

bool classify(const float *cls, bert_prediction_t *pred)
{
  Tensor *dw = IS_FIND_TENSOR("head.dev.w"), *db = IS_FIND_TENSOR("head.dev.b");
  Tensor *aw = IS_FIND_TENSOR("head.act.w"), *ab = IS_FIND_TENSOR("head.act.b");
  Tensor *mw = IS_FIND_TENSOR("head.amt.w"), *mb = IS_FIND_TENSOR("head.amt.b");
  if (!tensor_shape(dw, "head.dev.w", 2, 3, kHidden) || !tensor_shape(db, "head.dev.b", 1, 3) ||
      !tensor_shape(aw, "head.act.w", 2, 4, kHidden) || !tensor_shape(ab, "head.act.b", 1, 4) ||
      !tensor_shape(mw, "head.amt.w", 2, 8, kHidden) || !tensor_shape(mb, "head.amt.b", 1, 8))
    return false;
  float dlog[3], alog[4], mlog[8];
  const Tensor *ws[] = {dw, aw, mw};
  const Tensor *bs[] = {db, ab, mb};
  float *outs[] = {dlog, alog, mlog};
  const int counts[] = {3, 4, 8};
  for (int h = 0; h < 3; ++h)
  {
    for (int o = 0; o < counts[h]; ++o)
    {
      float sum = GET_WEIGHT_VALUE(bs[h], o);
      for (int i = 0; i < kHidden; ++i)
        sum += GET_WEIGHT_VALUE(ws[h], (size_t)o * kHidden + i) * cls[i];
      outs[h][o] = sum;
    }
  }
  int d, a, m;
  softmax_confidence(dlog, 3, &d, &pred->confidence_device);
  softmax_confidence(alog, 4, &a, &pred->confidence_action);
  softmax_confidence(mlog, 8, &m, &pred->confidence_amount);
  pred->reserved = 0;
  if (a == 3)
  {
    pred->device = 255;
    pred->action = 3;
    pred->amount = 255;
    pred->decision = 2;
    return true;
  }
  pred->device = (uint8_t)d;
  pred->action = (uint8_t)a;
  pred->amount = (uint8_t)(a == 1 ? 0 : m);
  const uint8_t confidence = fminf(pred->confidence_device, fminf(pred->confidence_action, pred->confidence_amount));
  pred->decision = confidence >= (uint8_t)(kConfidenceThreshold * 100.0f) ? 0 : 1;
  return true;
}

} // namespace

bool IS_INIT_BERT_INFERENCE(const esp_partition_t *partition, bert_weight_header_t *header_out)
{
  if (!partition || !header_out)
    return false;
  bert_weight_header_t hdr;
  if (esp_partition_read(partition, 0, &hdr, sizeof(hdr)) != ESP_OK || hdr.magic != kMagic || hdr.version != kVersion ||
      hdr.node_id < 1 || hdr.node_id > 4 || hdr.hidden_size != kHidden || hdr.num_layers != 8 || hdr.num_heads != kHeads ||
      hdr.head_dim != kHeadDim || hdr.ffn_size != kFfn || hdr.n_tensors > 160)
  {
    ESP_LOGE(kTag, "Unsupported/missing model file");
    return false;
  }
  if (g_mapping)
  {
    esp_partition_munmap(g_mapping_handle);
    g_mapping = nullptr;
  }
  if (esp_partition_mmap(partition, 0, partition->size, ESP_PARTITION_MMAP_DATA, (const void **)&g_mapping, &g_mapping_handle) != ESP_OK)
  {
    ESP_LOGE(kTag, "Could not map model partition into flash address space");
    return false;
  }
  g_mapping_size = partition->size;
  g_header = hdr;
  g_tensor_count = hdr.n_tensors;
  for (size_t i = 0; i < g_tensor_count; ++i)
  {
    tensor_entry_t e;
    const size_t dir_offset = sizeof(bert_weight_header_t) + i * sizeof(tensor_entry_t);
    if (dir_offset + sizeof(e) > g_mapping_size)
      return false;
    memcpy(&e, g_mapping + dir_offset, sizeof(e));
    if (!memchr(e.name, '\0', sizeof(e.name)) || e.offset > g_mapping_size || e.size > g_mapping_size - e.offset ||
        (e.dtype != kDtypeFp16 && e.dtype != kDtypeFp32))
    {
      ESP_LOGE(kTag, "Invalid tensor directory entry %u", (unsigned)i);
      return false;
    }
    size_t elements = 1;
    if (e.ndim == 0 || e.ndim > 4)
      return false;
    for (uint8_t d = 0; d < e.ndim; ++d)
      elements *= e.shape[d];
    const size_t element_size = e.dtype == kDtypeFp16 ? 2 : 4;
    if (elements * element_size != e.size)
    {
      ESP_LOGE(kTag, "Tensor byte count mismatch for %s", e.name);
      return false;
    }
    memcpy(g_tensors[i].name, e.name, sizeof(e.name));
    g_tensors[i].data = g_mapping + e.offset;
    g_tensors[i].dtype = e.dtype;
    g_tensors[i].ndim = e.ndim;
    memcpy(g_tensors[i].shape, e.shape, sizeof(e.shape));
    g_tensors[i].size = e.size;
  }
  if (!allocate_workspace())
    return false;
  *header_out = hdr;
  ESP_LOGI(kTag, "Mapped %u tensors from model partition (%u bytes)", (unsigned)g_tensor_count, (unsigned)g_mapping_size);
  return true;
}

bool IS_RUN_BERT_INFERENCE(uint8_t node_id, uint16_t token_count, const uint8_t *input, uint8_t *output, bert_prediction_t *prediction)
{
  if (
    !input || !g_mapping || !g_work.hidden_a || token_count < 2 || token_count > kMaxTokens || node_id != g_header.node_id)
    return false;
  // Node 4 classifies the final hidden state and does not emit another hidden-state buffer.
  // Nodes 1-3 must provide output for the next node in the chain.
  if ((node_id == 4 && !prediction) || (node_id != 4 && !output))
    return false;
  if (node_id == 1)
  {
    Tensor *word = IS_FIND_TENSOR("emb.word.w"), *pos = IS_FIND_TENSOR("emb.pos.w");
    Tensor *type = IS_FIND_TENSOR("emb.type.w"), *lnw = IS_FIND_TENSOR("emb.ln.w");
    Tensor *lnb = IS_FIND_TENSOR("emb.ln.b");
    if (!tensor_shape(word, "emb.word.w", 2, g_header.vocab_size, kHidden) ||
        !tensor_shape(pos, "emb.pos.w", 2, g_header.max_pos, kHidden) || !tensor_shape(type, "emb.type.w", 2, 2, kHidden) ||
        !tensor_shape(lnw, "emb.ln.w", 1, kHidden) || !tensor_shape(lnb, "emb.ln.b", 1, kHidden))
      return false;
    for (int t = 0; t < token_count; ++t)
    {
      uint16_t id;
      memcpy(&id, input + (size_t)t * 2, sizeof(id));
      if (id >= g_header.vocab_size || t >= g_header.max_pos)
      {
        ESP_LOGE(kTag, "Token/position out of range: id=%u pos=%d", id, t);
        return false;
      }
      float *row = g_work.hidden_a + (size_t)t * kHidden;
      for (int i = 0; i < kHidden; ++i)
        row[i] = GET_WEIGHT_VALUE(word, (size_t)id * kHidden + i) + GET_WEIGHT_VALUE(pos, (size_t)t * kHidden + i) + GET_WEIGHT_VALUE(type, i);
    }
    if (!IS_APPLY_LAYER_NORM_RESIDUAL(g_work.hidden_a, nullptr, g_work.hidden_b, token_count, lnw, lnb))
      return false;
    memcpy(g_work.hidden_a, g_work.hidden_b, (size_t)token_count * kHidden * sizeof(float));
  }
  else
  {
    for (size_t i = 0; i < (size_t)token_count * kHidden; ++i)
      g_work.hidden_a[i] = FP16_TO_FLOAT(input + i * 2);
  }

  float *result = run_layers(g_header.layer_start, g_header.layer_end, token_count);
  if (!result)
    return false;
  if (node_id == 4)
  {
    return prediction && classify(result, prediction);
  }
  for (size_t i = 0; i < (size_t)token_count * kHidden; ++i)
    FLOAT_TO_FP16(output + i * 2, result[i]);
  return true;
}
