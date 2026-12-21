# Data

`pllm_catalog.npz`, the arm catalog of the PersonalLLM task (Appendix C.10, Table 25), is not
included. It is derived from the PersonalLLM dataset (Siah et al., 2024; [namkoong-lab/PersonalLLM](https://huggingface.co/datasets/namkoong-lab/PersonalLLM)
on Hugging Face, CC BY 4.0). Download the dataset's train and test parquet files and build it with

```bash
pip install pandas pyarrow
python campaigns/make_pllm_catalog.py TRAIN.parquet TEST.parquet data/pllm_catalog.npz
```

The files used for the paper have SHA-256
`a9f10d65b6d5c71a3c96ff69bb702357c32d38f7695eb05be0a8eef343f7ab88` (train) and
`92b6daccd6232874af757569814ab63fb3bc3448e1dbbe00791ce2e98a608ab2` (test); the script prints the
hashes of the files it reads. The resulting catalog has 10,402 prompts with 8 responses each,
minimum persona distance (gap) 0.4577515909688048 and lambda_x 0.01658652393321181; these values
are also written into the PersonalLLM configurations in `campaigns/configs/pllm/`.

Only the PersonalLLM campaign, the PersonalLLM rows of the extensions and two tests need the file;
the tests are skipped while it is missing.
