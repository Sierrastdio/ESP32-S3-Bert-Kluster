#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

bool IS_TOKENIZER_LOAD_VOCAB(const char *path);
bool IS_TOKENIZER_ENCODE(const char *text, uint16_t *ids, size_t capacity, size_t *count);
bool IS_TOKENIZER_LOAD_VOCAB_MEM(const char *const *words, size_t n);