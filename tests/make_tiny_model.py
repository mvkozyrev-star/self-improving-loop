"""Builds a tiny random chat model on disk (no downloads), only to dry-run the loop code on CPU."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from transformers import PreTrainedTokenizerFast, LlamaConfig, LlamaForCausalLM
from loop import tasks as T
import random

out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/tiny_model"
rng = random.Random(0)
corpus = []
for t in T.TASKS:
    for split in ("train", "dev"):
        corpus += [x["q"] + " ANSWER: " + str(x["answer"]) for x in T.make_items(t, split, 40)]
corpus += ["You solve problems step by step. Method for this kind of problem: system user model"] * 5
tok = Tokenizer(models.BPE(unk_token="<unk>"))
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
specials = ["<pad>", "<bos>", "<eos>", "<unk>", "<|turn>", "<turn|>"]
tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=600, special_tokens=specials,
                                                     initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
template = ("{{ bos_token }}{% for m in messages %}<|turn>{{ m['role'] }}\n{{ m['content'] }}<turn|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|turn>model\n{% endif %}")
fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>",
                               unk_token="<unk>", chat_template=template)
fast.save_pretrained(out)
cfg = LlamaConfig(vocab_size=fast.vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                  bos_token_id=fast.bos_token_id, eos_token_id=fast.eos_token_id, pad_token_id=fast.pad_token_id)
LlamaForCausalLM(cfg).save_pretrained(out)
print("tiny model at", out, "vocab", fast.vocab_size)
