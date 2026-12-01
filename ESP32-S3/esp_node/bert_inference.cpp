#include "bert_inference.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "node_config.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *TAG = "BERT_INFER";
static const esp_partition_t *g_model_part = NULL;
static uint32_t g_tensor_dir_offset = 64;
static bool is_EMB = false, is_HEAD = false;
static uint8_t g_layer_start = 0, g_layer_end = 0;

bool IS_INIT_BERT_INFERENCE(const esp_partition_t *partition,
    bert_weight_header_t *header)
{
    if (!partition || !header)
    {
        return false;
    }
    if (esp_partition_read(partition, 0, header, sizeof(*header)) != ESP_OK ||
        header->magic != 0x42455254 || header->version != 1 ||
        header->node_id < 1 || header->node_id > 4 || !header->n_tensors ||
        header->hidden_size != CONFIG_HIDDEN_SIZE ||
        header->layer_start > header->layer_end ||
        header->layer_end >= header->num_layers ||
        64u + (uint32_t)header->n_tensors * sizeof(bert_tensor_entry_t) >
            partition->size)
    {
        return false;
    }
    g_model_part = partition;
    g_tensor_dir_offset = sizeof(*header);
    is_EMB = (header->flags & 1) != 0;
    is_HEAD = (header->flags & 2) != 0;
    g_layer_start = header->layer_start;
    g_layer_end = header->layer_end;
    return true;
}

static bool IS_FIND_TENSOR(const char *name, bert_tensor_entry_t *out)
{
    if (!g_model_part)
    {
        return false;
    }
    bert_weight_header_t hdr;
    if (esp_partition_read(g_model_part, 0, &hdr, sizeof(hdr)) != ESP_OK)
    {
        return false;
    }
    for (uint16_t i = 0; i < hdr.n_tensors; ++i)
    {
        bert_tensor_entry_t e;
        if (esp_partition_read(g_model_part,
                g_tensor_dir_offset + (uint32_t)i * sizeof(e), &e,
                sizeof(e)) != ESP_OK)
        {
            return false;
        }
        if (strncmp(e.name, name, sizeof(e.name)) == 0)
        {
            if (e.offset > g_model_part->size ||
                e.size > g_model_part->size - e.offset)
            {
                return false;
            }
            *out = e;
            return true;
        }
    }
    return false;
}

static bool IS_READ_TENSOR(const char *name, void *dst, size_t capacity,
    bert_tensor_entry_t *meta)
{
    bert_tensor_entry_t e;
    if (!IS_FIND_TENSOR(name, &e) || e.size > capacity)
    {
        return false;
    }
    if (esp_partition_read(g_model_part, e.offset, dst, e.size) != ESP_OK)
    {
        return false;
    }
    if (meta)
    {
        *meta = e;
    }
    return true;
}

// IEEE-754 half to float conversion used by exporter tensors marked FP16.
static inline float FP16_TO_FLOAT(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    int32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff, bits;
    if (exp == 0)
    {
        if (!mant)
        {
            bits = sign;
        }
        else
        {
            exp = 1;
            while (!(mant & 0x400))
            {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3ff;
            bits = sign | ((uint32_t)(exp + 112) << 23) | (mant << 13);
        }
    }
    else if (exp == 31)
    {
        bits = sign | 0x7f800000u | (mant << 13);
    }
    else
    {
        bits = sign | ((uint32_t)(exp + 112) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline float GET_WEIGHT_VALUE(const uint8_t *p, uint8_t dtype, size_t i)
{
    if (dtype == 1)
    {
        uint16_t h;
        memcpy(&h, p + i * 2, 2);
        return FP16_TO_FLOAT(h);
    }
    float f;
    memcpy(&f, p + i * 4, 4);
    return f;
}

static uint8_t *ALLOC_READ_TENSOR(const char *name, bert_tensor_entry_t *meta)
{
    bert_tensor_entry_t e;
    if (!IS_FIND_TENSOR(name, &e))
    {
        ESP_LOGE(TAG, "Missing tensor: %s", name);
        return NULL;
    }
    uint8_t *p =
        (uint8_t *)heap_caps_malloc(e.size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!p || !IS_READ_TENSOR(name, p, e.size, &e))
    {
        if (p)
        {
            free(p);
        }
        ESP_LOGE(TAG, "Cannot read tensor: %s", name);
        return NULL;
    }
    *meta = e;
    return p;
}

// Plain row-major y = x * W^T + b. W is stored as PyTorch [out, in].
static bool IS_APPLY_DENSE_TOKENS(const float *x, float *y, uint16_t n, uint16_t in_dim,
    uint16_t out_dim, const char *wname, const char *bname,
    bool is_GELU)
{
    bert_tensor_entry_t wm = {0}, bm = {0};
    uint8_t *w = ALLOC_READ_TENSOR(wname, &wm),
            *b = ALLOC_READ_TENSOR(bname, &bm);
    const size_t wbytes = (size_t)out_dim * in_dim * (wm.dtype == 1 ? 2 : 4);
    if (!w || !b || wm.ndim != 2 || wm.shape[0] != out_dim ||
        wm.shape[1] != in_dim || wm.size < wbytes || bm.size < out_dim * 4)
    {
        if (w)
        {
            free(w);
        }
        if (b)
        {
            free(b);
        }
        return false;
    }
    const float *bias = (const float *)b;
    for (uint16_t t = 0; t < n; ++t)
    {
        for (uint16_t o = 0; o < out_dim; ++o)
        {
            float sum = bias[o];
            for (uint16_t i = 0; i < in_dim; ++i)
            {
                sum += x[(size_t)t * in_dim + i] *
                    GET_WEIGHT_VALUE(w, wm.dtype, (size_t)o * in_dim + i);
            }
            if (is_GELU)
            {
                const float z = 0.7978845608f * (sum + 0.044715f * sum * sum * sum);
                sum = 0.5f * sum * (1.0f + tanhf(z));
            }
            y[(size_t)t * out_dim + o] = sum;
        }
    }
    free(w);
    free(b);
    return true;
}

static uint16_t FLOAT_TO_FP16(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000, mant = u & 0x7fffff;
    int exp = (int)((u >> 23) & 0xff) - 127 + 15;
    if (exp <= 0)
    {
        if (exp < -10)
        {
            return (uint16_t)sign;
        }
        mant = (mant | 0x800000) >> (1 - exp);
        return (uint16_t)(sign + ((mant + 0x1000) >> 13));
    }
    if (exp >= 31)
    {
        return (uint16_t)(sign | 0x7c00);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000) >> 13));
}

static bool IS_APPLY_LAYER_NORM_RESIDUAL(float *x, const float *res, uint16_t n,
    const char *wn, const char *bn)
{
    bert_tensor_entry_t wm, bm;
    uint8_t *w = ALLOC_READ_TENSOR(wn, &wm), *b = ALLOC_READ_TENSOR(bn, &bm);
    if (!w || !b || wm.size < CONFIG_HIDDEN_SIZE * 4 ||
        bm.size < CONFIG_HIDDEN_SIZE * 4)
    {
        if (w)
        {
            free(w);
        }
        if (b)
        {
            free(b);
        }
        return false;
    }
    const float *gamma = (const float *)w, *beta = (const float *)b;
    for (uint16_t t = 0; t < n; ++t)
    {
        float mean = 0, var = 0;
        for (int i = 0; i < CONFIG_HIDDEN_SIZE; ++i)
        {
            x[(size_t)t * CONFIG_HIDDEN_SIZE + i] +=
                res[(size_t)t * CONFIG_HIDDEN_SIZE + i];
            mean += x[(size_t)t * CONFIG_HIDDEN_SIZE + i];
        }
        mean /= CONFIG_HIDDEN_SIZE;
        for (int i = 0; i < CONFIG_HIDDEN_SIZE; ++i)
        {
            float d = x[(size_t)t * CONFIG_HIDDEN_SIZE + i] - mean;
            var += d * d;
        }
        float inv = 1.0f / sqrtf(var / CONFIG_HIDDEN_SIZE + 1.0e-12f);
        for (int i = 0; i < CONFIG_HIDDEN_SIZE; ++i)
        {
            x[(size_t)t * CONFIG_HIDDEN_SIZE + i] =
                (x[(size_t)t * CONFIG_HIDDEN_SIZE + i] - mean) * inv * gamma[i] +
                beta[i];
        }
    }
    free(w);
    free(b);
    return true;
}

static bool IS_APPLY_TRANSFORMER_LAYER(float *x, uint16_t n, uint8_t li)
{
    const size_t hs = (size_t)n * CONFIG_HIDDEN_SIZE;
    float *q = (float *)heap_caps_malloc(hs * 4,
              MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT),
          *k = (float *)heap_caps_malloc(hs * 4,
              MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    float *v = (float *)heap_caps_malloc(hs * 4,
              MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT),
          *ctx = (float *)heap_caps_malloc(hs * 4,
              MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    float *tmp = (float *)heap_caps_malloc(hs * 4,
              MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT),
          *ff = (float *)heap_caps_malloc((size_t)n * 2048 * 4,
              MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!q || !k || !v || !ctx || !tmp || !ff)
    {
        if (q)
        {
            free(q);
        }
        if (k)
        {
            free(k);
        }
        if (v)
        {
            free(v);
        }
        if (ctx)
        {
            free(ctx);
        }
        if (tmp)
        {
            free(tmp);
        }
        if (ff)
        {
            free(ff);
        }
        return false;
    }
    char name[40];
    bool is_OK = true;
    snprintf(name, sizeof(name), "l%u.attn.q.w", li);
    char wn[40];
    strcpy(wn, name);
    snprintf(name, sizeof(name), "l%u.attn.q.b", li);
    is_OK = IS_APPLY_DENSE_TOKENS(x, q, n, 512, 512, wn, name, false);
    snprintf(wn, sizeof(wn), "l%u.attn.k.w", li);
    snprintf(name, sizeof(name), "l%u.attn.k.b", li);
    is_OK = is_OK && IS_APPLY_DENSE_TOKENS(x, k, n, 512, 512, wn, name, false);
    snprintf(wn, sizeof(wn), "l%u.attn.v.w", li);
    snprintf(name, sizeof(name), "l%u.attn.v.b", li);
    is_OK = is_OK && IS_APPLY_DENSE_TOKENS(x, v, n, 512, 512, wn, name, false);
    if (is_OK)
    {
        for (int h = 0; h < 8; h++)
        {
            for (uint16_t i = 0; i < n; i++)
            {
                float scores[CONFIG_MAX_TOKENS], mx = -1.0e30f;
                for (uint16_t j = 0; j < n; j++)
                {
                    float s = 0;
                    for (int d = 0; d < 64; d++)
                    {
                        s += q[(size_t)i * 512 + h * 64 + d] *
                            k[(size_t)j * 512 + h * 64 + d];
                    }
                    scores[j] = s * 0.125f;
                    if (scores[j] > mx)
                    {
                        mx = scores[j];
                    }
                }
                float total = 0;
                for (uint16_t j = 0; j < n; j++)
                {
                    scores[j] = expf(scores[j] - mx);
                    total += scores[j];
                }
                for (int d = 0; d < 64; d++)
                {
                    float s = 0;
                    for (uint16_t j = 0; j < n; j++)
                    {
                        s += (scores[j] / total) * v[(size_t)j * 512 + h * 64 + d];
                    }
                    ctx[(size_t)i * 512 + h * 64 + d] = s;
                }
            }
        }
        snprintf(wn, sizeof(wn), "l%u.attn.o.w", li);
        snprintf(name, sizeof(name), "l%u.attn.o.b", li);
        is_OK = IS_APPLY_DENSE_TOKENS(ctx, tmp, n, 512, 512, wn, name, false) &&
            IS_APPLY_LAYER_NORM_RESIDUAL(
                tmp, x, n,
                (snprintf(name, sizeof(name), "l%u.attn.ln.w", li), name),
                (snprintf(wn, sizeof(wn), "l%u.attn.ln.b", li), wn));
    }
    if (is_OK)
    {
        snprintf(wn, sizeof(wn), "l%u.ffn.w1", li);
        snprintf(name, sizeof(name), "l%u.ffn.b1", li);
        is_OK = IS_APPLY_DENSE_TOKENS(tmp, ff, n, 512, 2048, wn, name, true);
        if (is_OK)
        {
            snprintf(wn, sizeof(wn), "l%u.ffn.w2", li);
            snprintf(name, sizeof(name), "l%u.ffn.b2", li);
            is_OK = IS_APPLY_DENSE_TOKENS(ff, ctx, n, 2048, 512, wn, name, false);
        }
        if (is_OK)
        {
            is_OK = IS_APPLY_LAYER_NORM_RESIDUAL(
                ctx, tmp, n, (snprintf(name, sizeof(name), "l%u.ffn.ln.w", li), name),
                (snprintf(wn, sizeof(wn), "l%u.ffn.ln.b", li), wn));
        }
        if (is_OK)
        {
            memcpy(x, ctx, hs * 4);
        }
    }
    free(q);
    free(k);
    free(v);
    free(ctx);
    free(tmp);
    free(ff);
    return is_OK;
}

bool IS_RUN_BERT_INFERENCE(uint16_t count, const uint8_t *in, uint8_t *out,
    size_t data_bytes)
{
    const size_t elems = (size_t)count * CONFIG_HIDDEN_SIZE;
    float *x = (float *)heap_caps_malloc(elems * sizeof(float),
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!x)
    {
        return false;
    }
    if (is_EMB)
    {
        bert_weight_header_t hdr;
        bert_tensor_entry_t ew, ep, et, lw, lb;
        uint8_t *word = ALLOC_READ_TENSOR("emb.word.w", &ew),
                *pos = ALLOC_READ_TENSOR("emb.pos.w", &ep),
                *type = ALLOC_READ_TENSOR("emb.type.w", &et),
                *gamma = ALLOC_READ_TENSOR("emb.ln.w", &lw),
                *beta = ALLOC_READ_TENSOR("emb.ln.b", &lb);
        if (!word || !pos || !type || !gamma || !beta ||
            esp_partition_read(g_model_part, 0, &hdr, sizeof(hdr)) != ESP_OK)
        {
            if (word)
            {
                free(word);
            }
            if (pos)
            {
                free(pos);
            }
            if (type)
            {
                free(type);
            }
            if (gamma)
            {
                free(gamma);
            }
            if (beta)
            {
                free(beta);
            }
            free(x);
            return false;
        }
        const uint16_t *ids = (const uint16_t *)in;
        const float *g = (const float *)gamma, *b = (const float *)beta;
        for (uint16_t t = 0; t < count; t++)
        {
            if (ids[t] >= hdr.vocab_size || t >= hdr.max_pos)
            {
                free(word);
                free(pos);
                free(type);
                free(gamma);
                free(beta);
                free(x);
                return false;
            }
            float mean = 0, var = 0;
            for (int d = 0; d < 512; d++)
            {
                x[(size_t)t * 512 + d] =
                    GET_WEIGHT_VALUE(word, ew.dtype, (size_t)ids[t] * 512 + d) +
                    GET_WEIGHT_VALUE(pos, ep.dtype, (size_t)t * 512 + d) +
                    GET_WEIGHT_VALUE(type, et.dtype, d);
                mean += x[(size_t)t * 512 + d];
            }
            mean /= 512;
            for (int d = 0; d < 512; d++)
            {
                float z = x[(size_t)t * 512 + d] - mean;
                var += z * z;
            }
            float inv = 1.0f / sqrtf(var / 512 + 1.0e-12f);
            for (int d = 0; d < 512; d++)
            {
                x[(size_t)t * 512 + d] =
                    (x[(size_t)t * 512 + d] - mean) * inv * g[d] + b[d];
            }
        }
        free(word);
        free(pos);
        free(type);
        free(gamma);
        free(beta);
    }
    else
    {
        for (size_t i = 0; i < elems; i++)
        {
            uint16_t h;
            memcpy(&h, in + i * 2, 2);
            x[i] = FP16_TO_FLOAT(h);
        }
    }
    bool is_OK = true;
    for (uint8_t li = g_layer_start; li <= g_layer_end && is_OK; li++)
    {
        is_OK = IS_APPLY_TRANSFORMER_LAYER(x, count, li);
    }
    if (is_OK && is_HEAD)
    {
        bert_weight_header_t hdr;
        if (esp_partition_read(g_model_part, 0, &hdr, sizeof(hdr)) != ESP_OK)
        {
            free(x);
            return false;
        }
        const char *heads[3] = {"dev", "act", "amt"};
        uint8_t classes[3] = {hdr.dev_classes, hdr.act_classes, hdr.amt_classes};
        for (int h = 0; h < 3; h++)
        {
            if (classes[h] == 0 || classes[h] > 8)
            {
                free(x);
                return false;
            }
        }
        for (int h = 0; h < 3 && is_OK; h++)
        {
            char wn[40], bn[40];
            float logits[8];
            snprintf(wn, sizeof(wn), "head.%s.w", heads[h]);
            snprintf(bn, sizeof(bn), "head.%s.b", heads[h]);
            is_OK = IS_APPLY_DENSE_TOKENS(x, logits, 1, 512, classes[h], wn, bn, false);
            if (is_OK)
            {
                uint8_t best = 0;
                for (uint8_t j = 1; j < classes[h]; j++)
                {
                    if (logits[j] > logits[best])
                    {
                        best = j;
                    }
                }
                out[h] = best;
            }
        }
    }
    else if (is_OK)
    {
        if (data_bytes != elems * 2)
        {
            is_OK = false;
        }
        else
        {
            for (size_t i = 0; i < elems; i++)
            {
                uint16_t h = FLOAT_TO_FP16(x[i]);
                memcpy(out + i * 2, &h, 2);
            }
        }
    }
    free(x);
    return is_OK;
}
