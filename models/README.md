# Model weights (not in git)

Get the weights zip from Teams and place the files like this:

```
models/
├── unet_best.pt                         # Siamese U-Net damage model (team-trained)
└── mask2former_friend/
    ├── config.json                      # already in git
    └── model.safetensors                # teammate-trained Mask2Former (one class: building)
```

The VLM (Qwen3.5-2B) comes from Ollama: `ollama pull qwen3.5:2b-q8_0`.
