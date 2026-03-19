"""Quick inference script for parameter-golf models."""
import sys
import torch
import sentencepiece as spm

# Import model class from the training script
sys.path.insert(0, ".")
from pr52_adamw_beta_init import GPT, Hyperparameters, quantize_state_dict_int8, dequantize_state_dict_int8

def load_model(model_path, device="cuda"):
    args = Hyperparameters()
    model = GPT(
        vocab_size=args.vocab_size,
        num_layers=args.num_layers,
        model_dim=args.model_dim,
        num_heads=args.num_heads,
        num_kv_heads=args.num_kv_heads,
        mlp_mult=args.mlp_mult,
        tie_embeddings=args.tie_embeddings,
        tied_embed_init_std=args.tied_embed_init_std,
        logit_softcap=args.logit_softcap,
        rope_base=args.rope_base,
        qk_gain_init=args.qk_gain_init,
    ).to(device)

    if model_path.endswith(".ptz"):
        import zlib, io
        raw = open(model_path, "rb").read()
        decompressed = zlib.decompress(raw)
        obj = torch.load(io.BytesIO(decompressed), map_location=device, weights_only=True)
        state_dict = dequantize_state_dict_int8(obj)
    else:
        state_dict = torch.load(model_path, map_location=device, weights_only=True)

    model.load_state_dict(state_dict)
    model.eval()
    return model

@torch.no_grad()
def generate(model, sp, prompt, max_tokens=200, temperature=0.8, device="cuda"):
    tokens = sp.encode(prompt)
    input_ids = torch.tensor([tokens], dtype=torch.long, device=device)

    for _ in range(max_tokens):
        # Only use last 4096 tokens (seq_len limit)
        x = input_ids[:, -4096:]
        # Need to create dummy targets for forward, but we'll compute logits manually
        logits = model.tok_emb(x)
        import torch.nn.functional as F
        logits = F.rms_norm(logits, (logits.size(-1),))
        x0 = logits
        skips = []
        for i in range(model.num_encoder_layers):
            logits = model.blocks[i](logits, x0)
            skips.append(logits)
        for i in range(model.num_decoder_layers):
            if skips:
                logits = logits + model.skip_weights[i].to(dtype=logits.dtype)[None, None, :] * skips.pop()
            logits = model.blocks[model.num_encoder_layers + i](logits, x0)
        logits = model.final_norm(logits)
        if model.tie_embeddings:
            logits = F.linear(logits, model.tok_emb.weight)
        else:
            logits = model.lm_head(logits)
        logits = model.logit_softcap * torch.tanh(logits / model.logit_softcap)
        logits = logits[:, -1, :] / temperature

        probs = torch.softmax(logits.float(), dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        input_ids = torch.cat([input_ids, next_token], dim=1)

        # Decode and print incrementally
        decoded = sp.decode(input_ids[0].tolist())
        sys.stdout.write(f"\r{decoded}")
        sys.stdout.flush()

    print()
    return sp.decode(input_ids[0].tolist())

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sp = spm.SentencePieceProcessor(model_file="./data/tokenizers/fineweb_1024_bpe.model")

    prompt = sys.argv[1] if len(sys.argv) > 1 else "The meaning of life is"
    model_path = sys.argv[2] if len(sys.argv) > 2 else "./final_model.pt"

    print(f"Loading model from {model_path}...")
    model = load_model(model_path, device)
    print(f"Generating from prompt: '{prompt}'\n")

    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        generate(model, sp, prompt, max_tokens=200, temperature=0.8, device=device)
