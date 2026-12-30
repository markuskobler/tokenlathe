// Loads a real model and checks its greedy reply, which backends_test can't.
// Takes the path of the model, which MODULE.bazel pins.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "llama.h"

#define CHECK(condition)                                           \
  if (!(condition)) {                                              \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
    std::exit(1);                                                  \
  }

int main(int argc, char** argv) {
  // CPUs round differently, so the reply must win each token by a wide margin.
  const std::string prompt = "A B C D E F G";
  // " H I J K L M N O"
  const std::vector<llama_token> expected = {472, 358, 619, 730,
                                             444, 386, 451, 506};

  CHECK(argc == 2);
  llama_backend_init();
  llama_model* model =
      llama_model_load_from_file(argv[1], llama_model_default_params());
  CHECK(model != nullptr);
  llama_context_params params = llama_context_default_params();
  params.n_ctx = 256;
  llama_context* context = llama_init_from_model(model, params);
  CHECK(context != nullptr);
  llama_batch_ext* batch = llama_batch_ext_init(context);
  llama_sampler* sampler = llama_sampler_init_greedy();

  std::vector<llama_token> input(prompt.size());
  const int count =
      llama_tokenize(llama_model_get_vocab(model), prompt.data(), prompt.size(),
                     input.data(), input.size(), false, false);
  CHECK(count > 0);
  input.resize(count);

  std::vector<llama_token> reply;
  llama_pos position = 0;
  while (reply.size() < 8) {
    llama_batch_ext_clear(batch);
    int last = -1;
    for (llama_token token : input) {
      last = llama_batch_ext_add_token(batch, 0, token);
      CHECK(last >= 0);
      CHECK(llama_batch_ext_set_pos(batch, last, &position));
      position++;
    }
    CHECK(llama_batch_ext_set_output_logits(batch, last, true));
    CHECK(llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) == 0);
    reply.push_back(llama_sampler_sample(sampler, context, last));
    input = {reply.back()};
  }

  std::printf("reply:");
  for (llama_token token : reply) std::printf(" %d", token);
  std::printf("\n");

  // Metal aborts at exit if a context is still alive.
  llama_sampler_free(sampler);
  llama_batch_ext_free(batch);
  llama_free(context);
  llama_model_free(model);
  llama_backend_free();

  CHECK(reply == expected);
}
