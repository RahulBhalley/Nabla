// llama.cpp's decoded weights, token ids, scores and greedy tokens for one GGUF file, for
// Tests/NablaTests/GGUFTests.swift to compare with. With Homebrew's llama.cpp:
//
//   clang++ -std=c++17 -O2 scripts/llama_cpp_reference.cpp -o /tmp/reference \
//     -I/opt/homebrew/opt/llama.cpp/include -I/opt/homebrew/opt/ggml/include \
//     -L/opt/homebrew/opt/llama.cpp/lib -L/opt/homebrew/opt/ggml/lib -lllama -lggml -lggml-base
//   /tmp/reference model.gguf out
//   NABLA_GGUF_FIXTURES=out scripts/swiftw test -c release --filter LlamaCpp
//
// `out` is a folder of one such folder for each model. llama.cpp also rounds the activations
// when weights are quantized, so its scores differ a little. To compare with float activations,
// run this on `llama-quantize --allow-requantize model.gguf full.gguf F32` and set "model" in
// reference.json back to the quantized file.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "ggml.h"
#include "gguf.h"
#include "llama.h"

static void check(bool ok, const char* what) {
  if (!ok) { fprintf(stderr, "failed: %s\n", what); exit(1); }
}

// The first and last 16 rows of every matrix, decoded by ggml.
static void dump_weights(const char* model, const std::string& path) {
  ggml_context* data = nullptr;
  gguf_init_params params = {false, &data};
  gguf_context* file = gguf_init_from_file(model, params);
  check(file, "reading the file");
  FILE* out = fopen(path.c_str(), "wb");
  check(out, "writing weights");
  for (int64_t i = 0; i < gguf_get_n_tensors(file); i++) {
    const char* name = gguf_get_tensor_name(file, i);
    ggml_tensor* t = ggml_get_tensor(data, name);
    if (ggml_n_dims(t) != 2) continue;
    const int64_t columns = t->ne[0], rows = t->ne[1];
    const int64_t count = std::min<int64_t>(rows, 16);
    for (int64_t first : {int64_t(0), rows - count}) {
      std::vector<float> values(count * columns);
      const char* from = (const char*)t->data + first * t->nb[1];
      const auto* traits = ggml_get_type_traits(t->type);
      for (int64_t r = 0; r < count; r++) {
        const void* row = from + r * t->nb[1];
        float* to = values.data() + r * columns;
        if (t->type == GGML_TYPE_F32) memcpy(to, row, columns * 4);
        else if (t->type == GGML_TYPE_F16) ggml_fp16_to_fp32_row((const ggml_fp16_t*)row, to, columns);
        else traits->to_float(row, to, columns);
      }
      const uint32_t length = strlen(name);
      const uint64_t header[3] = {uint64_t(first), uint64_t(count), uint64_t(columns)};
      fwrite(&length, 4, 1, out);
      fwrite(name, 1, length, out);
      fwrite(header, 8, 3, out);
      fwrite(values.data(), 4, values.size(), out);
    }
  }
  fclose(out);
  gguf_free(file);
}

static std::vector<llama_token> tokenize(const llama_vocab* vocab, const std::string& text) {
  std::vector<llama_token> ids(text.size() + 16);
  const int n = llama_tokenize(vocab, text.data(), text.size(), ids.data(), ids.size(), false, true);
  check(n >= 0, "tokenizing");
  ids.resize(n);
  return ids;
}

static void print_ids(FILE* out, const std::vector<llama_token>& ids) {
  fputc('[', out);
  for (size_t i = 0; i < ids.size(); i++) fprintf(out, "%s%d", i ? "," : "", ids[i]);
  fputc(']', out);
}

int main(int argc, char** argv) {
  check(argc == 3, "usage: reference model.gguf output-folder");
  const std::string folder = argv[2];
  dump_weights(argv[1], folder + "/weights.bin");

  llama_log_set([](ggml_log_level, const char*, void*) {}, nullptr);
  llama_backend_init();
  auto model_params = llama_model_default_params();
  model_params.n_gpu_layers = 0;
  llama_model* model = llama_model_load_from_file(argv[1], model_params);
  check(model, "loading");
  const llama_vocab* vocab = llama_model_get_vocab(model);
  auto params = llama_context_default_params();
  params.n_ctx = 1024;
  params.n_batch = 1024;
  llama_context* context = llama_init_from_model(model, params);
  check(context, "making a context");
  const int size = llama_vocab_n_tokens(vocab);

  const auto chat = [](const std::string& question) {
    return "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n"
           "<|im_start|>user\n" + question + "<|im_end|>\n<|im_start|>assistant\n";
  };
  std::string rain;
  for (int i = 0; i < 40; i++) rain += "The rain in Spain stays mainly in the plain. ";
  const std::vector<std::string> prompts = {
      chat("What is the capital of France?"), chat("Write a Swift function that adds two numbers."),
      "The quick brown fox", chat("Count from one to ten."), rain};
  const std::vector<std::string> texts = {
      "Hello, world!", "I'm here; you're there. IT'S", "3.14159 1,000,000", "    def f(x):\n\treturn x**2  # square\n",
      "\n\n\n", "  trailing   ", u8"😀🎉 नमस्ते 你好 Привет مرحبا", u8"é e\u0301 ½ ²", "<|im_start|>user<|im_end|>",
      "https://example.com/a-b_c?d=1&e=%20#f", "if (a != b && c >= 10) { return \"x\"; }"};

  FILE* out = fopen((folder + "/reference.json").c_str(), "w");
  check(out, "writing");
  std::string path = argv[1], escaped;
  for (char c : path) { if (c == '"' || c == '\\') escaped += '\\'; escaped += c; }
  fprintf(out, "{\"model\":\"%s\",\"texts\":[", escaped.c_str());
  for (size_t i = 0; i < texts.size(); i++) {
    fprintf(out, "%s{\"bytes\":[", i ? "," : "");
    for (size_t j = 0; j < texts[i].size(); j++) fprintf(out, "%s%d", j ? "," : "", (unsigned char)texts[i][j]);
    fprintf(out, "],\"ids\":");
    print_ids(out, tokenize(vocab, texts[i]));
    fputc('}', out);
  }
  fprintf(out, "],\"prompts\":[");
  for (size_t i = 0; i < prompts.size(); i++) {
    std::vector<llama_token> ids = tokenize(vocab, prompts[i]), greedy;
    llama_memory_clear(llama_get_memory(context), true);
    std::vector<llama_token> input = ids;
    std::vector<float> first;
    for (int step = 0; step < 60; step++) {
      check(llama_decode(context, llama_batch_get_one(input.data(), input.size())) == 0, "decoding");
      const float* logits = llama_get_logits_ith(context, -1);
      if (step == 0) first.assign(logits, logits + size);
      const llama_token best = std::max_element(logits, logits + size) - logits;
      if (llama_vocab_is_eog(vocab, best)) break;
      greedy.push_back(best);
      input = {best};
    }
    fprintf(out, "%s{\"ids\":", i ? "," : "");
    print_ids(out, ids);
    fprintf(out, ",\"greedy\":");
    print_ids(out, greedy);
    fprintf(out, ",\"logits\":[");
    for (int j = 0; j < size; j++) fprintf(out, "%s%.6g", j ? "," : "", first[j]);
    fprintf(out, "]}");
    fprintf(stderr, "prompt %zu: %zu tokens, %zu generated\n", i, ids.size(), greedy.size());
  }
  fprintf(out, "]}\n");
  fclose(out);
  llama_free(context);
  llama_model_free(model);
}
