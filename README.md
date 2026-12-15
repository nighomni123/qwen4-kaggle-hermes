# Qwen4 on Kaggle

[Import the ablit notebook](kaggle-ablit/run_qwen4_ablit.ipynb) or use the Python scripts with Kaggle CLI. The ablit runner requests 131,072 tokens and one slot. The standard runner in [kaggle](kaggle/) requests 32,768 tokens.

## Run privately

1. Enable internet and two T4 GPUs. Attach a trusted dataset with Linux executables named `llama-server` and `cloudflared` and all matching GGUF shards. Use a compatible CUDA build with draft MTP support. No binaries or weights are included.
2. Grant access to a strong, unique `LLAMA_API_KEY` in Kaggle Secrets. Optionally configure a new private `NTFY_TOPIC` for status messages.
3. Run the notebook. A public tunnel exposes the authenticated API. If Worker registration is unavailable, the private session prints the direct URL. Clear outputs before sharing. The runner stops after 11.5 hours.
4. For CLI use, replace the kernel ID and dataset source in the chosen kernel-metadata.json with your own values before uploading. Keep personalised copies out of Git.

## Optional Worker and Hermes

Set your Worker name and KV namespace ID in a local copy of the Wrangler template. Bind QWEN4_KV and configure Worker secrets API_KEY (same as LLAMA_API_KEY) and ADMIN_SECRET (a separate random value). Deploy the Worker and set CF_PROXY_URL to its HTTPS origin and CF_ADMIN_SECRET to the matching admin secret in Kaggle.

For Hermes, copy the environment template into your private configuration and set the API key. Replace the example endpoint and YOUR_MODEL_ID in the YAML snippet using the authenticated /v1/models response. Match context length to the running server before merging the snippet.
